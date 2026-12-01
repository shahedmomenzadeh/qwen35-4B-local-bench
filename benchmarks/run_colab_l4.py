#!/usr/bin/env python3
"""Autonomous vLLM benchmarking runner for Google Colab L4 GPU (24 GB VRAM).

Runs both:
- Suite `4b`: Qwen3.5-4B (7 phases: BF16 baseline + AWQ/FP8/MTP/Offload/Marlin/FlashInfer)
- Suite `large`: Qwen3-8B & Qwen3.5-9B (AWQ Marlin, FP8, BF16, FP8+MTP)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

HOST = "127.0.0.1"
PORT = 8000
HEALTH_URL = f"http://{HOST}:{PORT}/health"
STARTUP_TIMEOUT_SEC = 600
HEALTH_POLL_SEC = 5
BENCHMARK_TIMEOUT_SEC = 900
MIN_FREE_DISK_GB = 35.0

# Concurrency sweep settings (overridable via CLI flags).
CONCURRENCY_LEVELS: list[int] = [2]
INPUT_LEN = 1024
OUTPUT_LEN = 256
MIN_PROMPTS = 20
PROMPTS_PER_STREAM = 4  # num_prompts = max(MIN_PROMPTS, PROMPTS_PER_STREAM * concurrency)


@dataclass(frozen=True)
class PhaseConfig:
    """Configuration for a single benchmark phase."""

    name: str
    suite: str
    model: str
    server_args: list[str]
    env_overrides: dict[str, str] = field(default_factory=dict)


def build_phases() -> list[PhaseConfig]:
    """Build the 4B and larger-model benchmark matrix calibrated for L4 24 GB VRAM."""
    phase5a_4b_args = [
        "--quantization",
        "awq_marlin",
        "--attention-backend",
        "TRITON_ATTN",
        "--max-model-len",
        "16384",
        "--gpu-memory-utilization",
        "0.88",
        "--max-num-seqs",
        "16",
        "--kv-cache-dtype",
        "fp8",
        "--mamba-ssm-cache-dtype",
        "float16",
        "--enable-prefix-caching",
        "--enable-chunked-prefill",
        "--language-model-only",
    ]
    phase5b_4b_args = [
        "FLASHINFER" if arg == "TRITON_ATTN" else arg for arg in phase5a_4b_args
    ]

    return [
        # --- Suite 4B: Qwen3.5-4B (7 phases) ---
        PhaseConfig(
            name="phase0_bf16_baseline",
            suite="4b",
            model="Qwen/Qwen3.5-4B",
            server_args=[
                "--dtype",
                "bfloat16",
                "--attention-backend",
                "FLASH_ATTN",
                "--max-model-len",
                "16384",
                "--gpu-memory-utilization",
                "0.88",
                "--max-num-seqs",
                "16",
                "--enable-prefix-caching",
                "--language-model-only",
            ],
        ),
        PhaseConfig(
            name="phase1_naive_baseline",
            suite="4b",
            model="QuantTrio/Qwen3.5-4B-AWQ",
            server_args=[
                "--quantization",
                "awq",
                "--attention-backend",
                "FLASH_ATTN",
                "--max-model-len",
                "8192",
                "--gpu-memory-utilization",
                "0.85",
                "--max-num-seqs",
                "4",
                "--no-enable-prefix-caching",
                "--enforce-eager",
                "--language-model-only",
            ],
        ),
        PhaseConfig(
            name="phase2_kv_fp8_prefix_chunked",
            suite="4b",
            model="QuantTrio/Qwen3.5-4B-AWQ",
            server_args=[
                "--quantization",
                "awq",
                "--attention-backend",
                "TRITON_ATTN",
                "--max-model-len",
                "16384",
                "--gpu-memory-utilization",
                "0.88",
                "--max-num-seqs",
                "16",
                "--kv-cache-dtype",
                "fp8",
                "--mamba-ssm-cache-dtype",
                "float16",
                "--enable-prefix-caching",
                "--enable-chunked-prefill",
                "--language-model-only",
            ],
        ),
        PhaseConfig(
            name="phase3_fp8_mtp_spec",
            suite="4b",
            model="Qwen/Qwen3.5-4B",
            server_args=[
                "--quantization",
                "fp8",
                "--attention-backend",
                "TRITON_ATTN",
                "--max-model-len",
                "16384",
                "--gpu-memory-utilization",
                "0.88",
                "--max-num-seqs",
                "16",
                "--kv-cache-dtype",
                "fp8",
                "--mamba-ssm-cache-dtype",
                "float16",
                "--enable-prefix-caching",
                "--speculative-config",
                '{"method": "mtp", "num_speculative_tokens": 3}',
                "--language-model-only",
            ],
        ),
        PhaseConfig(
            name="phase4_cpu_kv_offload",
            suite="4b",
            model="QuantTrio/Qwen3.5-4B-AWQ",
            server_args=[
                "--quantization",
                "awq",
                "--attention-backend",
                "TRITON_ATTN",
                "--max-model-len",
                "16384",
                "--gpu-memory-utilization",
                "0.88",
                "--max-num-seqs",
                "16",
                "--kv-cache-dtype",
                "fp8",
                "--mamba-ssm-cache-dtype",
                "float16",
                "--enable-prefix-caching",
                "--kv-offloading-backend",
                "native",
                "--kv-offloading-size",
                "6",
                "--language-model-only",
            ],
        ),
        PhaseConfig(
            name="phase5a_awq_marlin_compile",
            suite="4b",
            model="QuantTrio/Qwen3.5-4B-AWQ",
            server_args=phase5a_4b_args,
        ),
        PhaseConfig(
            name="phase5b_flashinfer",
            suite="4b",
            model="QuantTrio/Qwen3.5-4B-AWQ",
            server_args=phase5b_4b_args,
        ),
        # --- Suite Large: Qwen3-8B & Qwen3.5-9B ---
        PhaseConfig(
            name="qwen3_8b_awq_marlin",
            suite="large",
            model="Qwen/Qwen3-8B-AWQ",
            server_args=[
                "--quantization",
                "awq_marlin",
                "--attention-backend",
                "TRITON_ATTN",
                "--max-model-len",
                "16384",
                "--gpu-memory-utilization",
                "0.88",
                "--max-num-seqs",
                "16",
                "--kv-cache-dtype",
                "fp8",
                "--enable-prefix-caching",
                "--enable-chunked-prefill",
            ],
        ),
        PhaseConfig(
            name="qwen3_8b_fp8",
            suite="large",
            model="Qwen/Qwen3-8B",
            server_args=[
                "--quantization",
                "fp8",
                "--attention-backend",
                "TRITON_ATTN",
                "--max-model-len",
                "16384",
                "--gpu-memory-utilization",
                "0.88",
                "--max-num-seqs",
                "16",
                "--kv-cache-dtype",
                "fp8",
                "--enable-prefix-caching",
                "--enable-chunked-prefill",
            ],
        ),
        PhaseConfig(
            name="qwen3_8b_bf16",
            suite="large",
            model="Qwen/Qwen3-8B",
            server_args=[
                "--dtype",
                "bfloat16",
                "--attention-backend",
                "FLASH_ATTN",
                "--max-model-len",
                "16384",
                "--gpu-memory-utilization",
                "0.88",
                "--max-num-seqs",
                "16",
                "--enable-prefix-caching",
                "--enable-chunked-prefill",
            ],
        ),
        PhaseConfig(
            name="qwen35_9b_awq_marlin",
            suite="large",
            model="QuantTrio/Qwen3.5-9B-AWQ",
            server_args=[
                "--quantization",
                "awq_marlin",
                "--attention-backend",
                "TRITON_ATTN",
                "--max-model-len",
                "16384",
                "--gpu-memory-utilization",
                "0.88",
                "--max-num-seqs",
                "16",
                "--kv-cache-dtype",
                "fp8",
                "--mamba-ssm-cache-dtype",
                "float16",
                "--enable-prefix-caching",
                "--enable-chunked-prefill",
                "--language-model-only",
            ],
        ),
        PhaseConfig(
            name="qwen35_9b_fp8",
            suite="large",
            model="Qwen/Qwen3.5-9B",
            server_args=[
                "--quantization",
                "fp8",
                "--attention-backend",
                "TRITON_ATTN",
                "--max-model-len",
                "16384",
                "--gpu-memory-utilization",
                "0.88",
                "--max-num-seqs",
                "16",
                "--kv-cache-dtype",
                "fp8",
                "--mamba-ssm-cache-dtype",
                "float16",
                "--enable-prefix-caching",
                "--enable-chunked-prefill",
                "--language-model-only",
            ],
        ),
        PhaseConfig(
            name="qwen35_9b_fp8_mtp",
            suite="large",
            model="Qwen/Qwen3.5-9B",
            server_args=[
                "--quantization",
                "fp8",
                "--attention-backend",
                "TRITON_ATTN",
                "--max-model-len",
                "16384",
                "--gpu-memory-utilization",
                "0.88",
                "--max-num-seqs",
                "16",
                "--kv-cache-dtype",
                "fp8",
                "--mamba-ssm-cache-dtype",
                "float16",
                "--enable-prefix-caching",
                "--speculative-config",
                '{"method": "mtp", "num_speculative_tokens": 3}',
                "--language-model-only",
            ],
        ),
    ]


def build_env(extra_env: dict[str, str] | None = None) -> dict[str, str]:
    """Build subprocess environment with safe vLLM runtime defaults."""
    env = os.environ.copy()
    env.update(
        {
            "VLLM_NO_USAGE_STATS": "1",
            "VLLM_USE_FLASHINFER_SAMPLER": "0",
            "PYTHONUNBUFFERED": "1",
        }
    )
    if extra_env:
        env.update(extra_env)
    return env


def get_free_disk_gb(path: Path) -> float:
    """Return available disk space in GiB for the filesystem holding path."""
    target = path if path.exists() else path.parent
    usage = shutil.disk_usage(target)
    return usage.free / (1024**3)


def clear_hf_hub_cache() -> None:
    """Remove cached HuggingFace model snapshots to reclaim disk space."""
    hf_home = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
    hub_dir = hf_home / "hub"
    if hub_dir.exists():
        print(f"[disk] Clearing HF hub cache at {hub_dir}...", flush=True)
        shutil.rmtree(hub_dir, ignore_errors=True)
        hub_dir.mkdir(parents=True, exist_ok=True)


def is_port_free(host: str = HOST, port: int = PORT) -> bool:
    """Check whether TCP port is free to bind (ignoring TIME_WAIT sockets)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(1.0)
        if sock.connect_ex((host, port)) == 0:
            return False
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
            return True
        except OSError:
            return False


def wait_for_port_free(timeout_sec: int = 60) -> bool:
    """Wait until the target port becomes free."""
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if is_port_free():
            return True
        time.sleep(1.0)
    return is_port_free()


def query_gpu_vram_mb() -> int | None:
    """Return current GPU memory used in MiB via nvidia-smi."""
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        first_line = res.stdout.strip().splitlines()[0].strip()
        return int(first_line)
    except Exception:
        return None


def query_gpu_compute_pids() -> list[int]:
    """Return active GPU compute process PIDs reported by nvidia-smi."""
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        return [int(line.strip()) for line in res.stdout.splitlines() if line.strip().isdigit()]
    except Exception:
        return []


def wait_for_gpu_release(timeout_sec: int = 30) -> None:
    """Wait until no compute processes remain on the GPU and VRAM drops below 500 MiB."""
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        pids = query_gpu_compute_pids()
        vram = query_gpu_vram_mb()
        if not pids and (vram is None or vram < 500):
            return
        time.sleep(1.0)


class VRAMSampler:
    """Background daemon thread polling nvidia-smi every second for peak VRAM."""

    def __init__(self, interval_sec: float = 1.0) -> None:
        self.interval_sec = interval_sec
        self.peak_mb: int | None = None
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _record_once(self) -> None:
        vram = query_gpu_vram_mb()
        if vram is not None and (self.peak_mb is None or vram > self.peak_mb):
            self.peak_mb = vram

    def start(self) -> None:
        self._record_once()
        self._thread.start()

    def stop(self) -> int | None:
        self._stop_event.set()
        self._thread.join(timeout=5.0)
        return self.peak_mb

    def _run(self) -> None:
        while not self._stop_event.is_set():
            self._record_once()
            self._stop_event.wait(self.interval_sec)


def stop_server(proc: subprocess.Popen[str] | None) -> None:
    """Terminate the vllm serve process group and wait for GPU memory release."""
    if proc is None:
        return
    try:
        if proc.poll() is None:
            pgid = os.getpgid(proc.pid)
            os.killpg(pgid, signal.SIGTERM)
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(pgid, signal.SIGKILL)
                proc.wait(timeout=10)
    except ProcessLookupError:
        pass
    except Exception as exc:
        print(f"[warn] Error while stopping server PID {proc.pid}: {exc}", flush=True)
    finally:
        wait_for_gpu_release(timeout_sec=30)
        wait_for_port_free(timeout_sec=60)


def wait_for_health(proc: subprocess.Popen[str]) -> tuple[bool, str]:
    """Poll /health every 5s up to STARTUP_TIMEOUT_SEC; fail fast if server exits."""
    deadline = time.monotonic() + STARTUP_TIMEOUT_SEC
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            return False, f"Server exited early with return code {rc}"
        try:
            with urllib.request.urlopen(HEALTH_URL, timeout=3) as resp:
                if resp.status == 200:
                    return True, "OK"
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
            pass
        time.sleep(HEALTH_POLL_SEC)
    return False, f"Startup timed out after {STARTUP_TIMEOUT_SEC}s"


def detect_oom(text: str) -> bool:
    """Check logs for CUDA/KV-cache/Mamba-block OOM indicators."""
    lower = text.lower()
    patterns = (
        "cuda out of memory",
        "outofmemoryerror",
        "less than desired gpu memory utilization",
        "no available memory for the cache blocks",
        "larger than the available kv cache memory",
        "to serve at least one request",
        "exceeds available mamba cache blocks",
    )
    return any(pat in lower for pat in patterns)


def _set_flag_value(args: list[str], flag: str, value: str) -> list[str]:
    """Set or append a `--flag value` pair in an argument list."""
    out = list(args)
    if flag in out:
        idx = out.index(flag)
        if idx + 1 < len(out):
            out[idx + 1] = value
            return out
    out.extend([flag, value])
    return out


def make_oom_args(server_args: list[str]) -> list[str]:
    """Retry configuration on OOM: utilization 0.80, halved max-model-len, max-num-seqs 8."""
    new_args = list(server_args)
    if "--max-model-len" in new_args:
        idx = new_args.index("--max-model-len")
        if idx + 1 < len(new_args):
            try:
                halved = max(2048, int(new_args[idx + 1]) // 2)
                new_args[idx + 1] = str(halved)
            except ValueError:
                pass
    new_args = _set_flag_value(new_args, "--gpu-memory-utilization", "0.80")
    new_args = _set_flag_value(new_args, "--max-num-seqs", "8")
    return new_args


def make_mtp_fallback_args(server_args: list[str]) -> list[str]:
    """Retry MTP speculative decoding with num_speculative_tokens=2 if 3 fails."""
    return _set_flag_value(
        server_args,
        "--speculative-config",
        '{"method": "mtp", "num_speculative_tokens": 2}',
    )


def _apply_overrides(server_args: list[str], overrides: dict[str, int | None]) -> list[str]:
    """Apply CLI overrides to flags that exist in the phase args."""
    out = list(server_args)
    for flag, val in overrides.items():
        if val is not None and flag in out:
            out = _set_flag_value(out, flag, str(val))
    return out


def extract_error_summary(server_log: str, bench_log: str = "") -> str:
    """Extract a concise error summary from server/benchmark logs."""
    combined = (server_log + "\n" + bench_log).splitlines()
    interesting = [
        line.strip()
        for line in combined
        if any(
            kw in line
            for kw in (
                "Error",
                "Exception",
                "FAILED",
                "out of memory",
                "OutOfMemoryError",
                "ValueError",
                "RuntimeError",
                "timed out",
            )
        )
    ]
    if interesting:
        return " | ".join(interesting[-5:])[:600]
    tail = [line.strip() for line in combined[-8:] if line.strip()]
    return " | ".join(tail)[:600]


def run_attempt(
    phase: PhaseConfig,
    server_args: list[str],
    env_overrides: dict[str, str],
    server_log_path: Path,
    bench_log_path: Path,
    results_dir: Path,
    vllm_bin: str,
) -> dict[str, object]:
    """Execute one server + benchmark attempt and clean up."""
    if not wait_for_port_free(timeout_sec=15):
        return {
            "success": False,
            "reason": f"Port {PORT} is still occupied before starting {phase.name}",
            "peak_vram_mb": None,
            "oom": False,
            "error_summary": f"Port {PORT} occupied",
            "command": [],
        }

    env = build_env(env_overrides)
    server_cmd = [
        vllm_bin,
        "serve",
        phase.model,
        "--host",
        HOST,
        "--port",
        str(PORT),
        *server_args,
    ]
    def make_bench_cmd(conc: int) -> list[str]:
        return [
            vllm_bin,
            "bench",
            "serve",
            "--model",
            phase.model,
            "--host",
            HOST,
            "--port",
            str(PORT),
            "--dataset-name",
            "random",
            "--random-input-len",
            str(INPUT_LEN),
            "--random-output-len",
            str(OUTPUT_LEN),
            "--num-prompts",
            str(max(MIN_PROMPTS, PROMPTS_PER_STREAM * conc)),
            "--max-concurrency",
            str(conc),
            "--percentile-metrics",
            "ttft,tpot,itl",
            "--save-result",
            "--result-dir",
            str(results_dir),
            "--result-filename",
            f"{phase.name}_c{conc}.json",
            "--metadata",
            f"phase={phase.name}",
            f"concurrency={conc}",
            f"input_len={INPUT_LEN}",
            f"output_len={OUTPUT_LEN}",
        ]

    proc: subprocess.Popen[str] | None = None
    sampler: VRAMSampler | None = None
    peak_vram_mb: int | None = None
    reason = ""
    success = False

    with open(server_log_path, "w", encoding="utf-8") as srv_log_file:
        srv_log_file.write(f"# Command: {' '.join(server_cmd)}\n")
        srv_log_file.write(f"# Env overrides: {json.dumps(env_overrides)}\n\n")
        srv_log_file.flush()

        try:
            proc = subprocess.Popen(
                server_cmd,
                env=env,
                stdout=srv_log_file,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=True,
            )

            ready, health_reason = wait_for_health(proc)
            if not ready:
                reason = health_reason
            else:
                sampler = VRAMSampler(interval_sec=1.0)
                sampler.start()
                print(f"[{phase.name}] Server healthy. Running benchmark...", flush=True)
                bench_logs: list[str] = []
                failures: list[str] = []
                for conc in CONCURRENCY_LEVELS:
                    bench_cmd = make_bench_cmd(conc)
                    print(f"[{phase.name}] concurrency={conc} ...", flush=True)
                    try:
                        bench_res = subprocess.run(
                            bench_cmd,
                            env=env,
                            capture_output=True,
                            text=True,
                            timeout=BENCHMARK_TIMEOUT_SEC,
                        )
                        bench_logs.append(
                            f"# Command: {' '.join(bench_cmd)}\n\n"
                            f"--- STDOUT ---\n{bench_res.stdout}\n"
                            f"--- STDERR ---\n{bench_res.stderr}\n"
                        )
                        if bench_res.returncode != 0:
                            failures.append(f"c{conc}: exit {bench_res.returncode}")
                    except subprocess.TimeoutExpired:
                        failures.append(f"c{conc}: timed out after {BENCHMARK_TIMEOUT_SEC}s")
                        break
                    if proc.poll() is not None:
                        failures.append(f"c{conc}: server died")
                        break
                bench_log_path.write_text("\n".join(bench_logs), encoding="utf-8")
                if failures:
                    reason = "; ".join(failures)
                    success = len(failures) < len(CONCURRENCY_LEVELS)
                    if success:
                        reason = "PARTIAL: " + reason
                else:
                    success = True
                    reason = "OK"
        finally:
            peak_vram_mb = sampler.stop() if sampler is not None else None
            stop_server(proc)

    server_text = (
        server_log_path.read_text(encoding="utf-8", errors="replace")
        if server_log_path.exists()
        else ""
    )
    bench_text = (
        bench_log_path.read_text(encoding="utf-8", errors="replace")
        if bench_log_path.exists()
        else ""
    )
    combined_text = server_text + "\n" + bench_text

    return {
        "success": success,
        "reason": reason,
        "peak_vram_mb": peak_vram_mb,
        "oom": detect_oom(combined_text),
        "error_summary": "" if success else extract_error_summary(server_text, bench_text),
        "command": server_cmd,
    }


def run_phase(
    phase: PhaseConfig,
    results_dir: Path,
    logs_dir: Path,
    vllm_bin: str,
) -> dict[str, object]:
    """Run a single phase with OOM and MTP fallbacks and write metadata JSON."""
    print(f"\n=== Starting {phase.name} [{phase.suite}] ({phase.model}) ===", flush=True)
    start_time = time.monotonic()

    for old in results_dir.glob(f"{phase.name}_c*.json"):
        old.unlink()

    server_log = logs_dir / f"{phase.name}.log"
    bench_log = logs_dir / f"{phase.name}_bench.log"
    current_args = list(phase.server_args)
    current_env = dict(phase.env_overrides)

    mtp_retry = False
    oom_retry = False

    attempt = run_attempt(
        phase, current_args, current_env, server_log, bench_log, results_dir, vllm_bin
    )

    if not attempt["success"] and phase.name in ("phase3_fp8_mtp_spec", "qwen35_9b_fp8_mtp"):
        if not attempt["oom"]:
            print(
                f"[{phase.name}] Startup/benchmark failed; retrying with num_speculative_tokens=2",
                flush=True,
            )
            mtp_retry = True
            current_args = make_mtp_fallback_args(current_args)
            attempt = run_attempt(
                phase,
                current_args,
                current_env,
                logs_dir / f"{phase.name}_mtp_retry.log",
                logs_dir / f"{phase.name}_mtp_retry_bench.log",
                results_dir,
                vllm_bin,
            )

    if not attempt["success"] and attempt["oom"]:
        print(
            f"[{phase.name}] OOM detected; retrying with --gpu-memory-utilization 0.80, "
            "halved --max-model-len, and --max-num-seqs 8",
            flush=True,
        )
        oom_retry = True
        current_args = make_oom_args(current_args)
        attempt = run_attempt(
            phase,
            current_args,
            current_env,
            logs_dir / f"{phase.name}_oom_retry.log",
            logs_dir / f"{phase.name}_oom_retry_bench.log",
            results_dir,
            vllm_bin,
        )

    if attempt["success"]:
        if oom_retry:
            status = "SUCCESS (OOM Retry)"
        elif mtp_retry:
            status = "SUCCESS (MTP Fallback)"
        else:
            status = "SUCCESS"
    elif oom_retry or attempt["oom"]:
        status = "OOM"
    elif "timed out" in str(attempt["reason"]).lower():
        status = "TIMEOUT"
    else:
        status = "FAILED"

    duration_sec = round(time.monotonic() - start_time, 2)
    meta = {
        "phase": phase.name,
        "suite": phase.suite,
        "model": phase.model,
        "status": status,
        "peak_vram_mb": attempt["peak_vram_mb"],
        "oom_retry": oom_retry,
        "mtp_retry": mtp_retry,
        "reason": attempt["reason"],
        "error_summary": attempt.get("error_summary", ""),
        "command": attempt.get("command", []),
        "env_overrides": current_env,
        "elapsed_sec": duration_sec,
        "duration_sec": duration_sec,
    }
    meta_path = results_dir / f"{phase.name}_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"=== Finished {phase.name}: status={status}, peak_vram_mb={meta['peak_vram_mb']}, "
        f"elapsed={duration_sec}s ===",
        flush=True,
    )
    return meta


def main() -> int:
    all_phases = build_phases()
    parser = argparse.ArgumentParser(
        description="Run vLLM Qwen3.5-4B and Qwen3-8B / Qwen3.5-9B benchmarks on Colab L4."
    )
    parser.add_argument(
        "--suite",
        choices=["4b", "large", "all"],
        default="4b",
        help="Benchmark suite to run (default: 4b).",
    )
    parser.add_argument(
        "--phases",
        nargs="+",
        choices=[p.name for p in all_phases],
        default=None,
        help="Optional explicit subset of phase names to run.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/content/colab_l4"),
        help="Base directory for results and logs (default: /content/colab_l4).",
    )
    parser.add_argument(
        "--vllm-bin",
        default=shutil.which("vllm") or "vllm",
        help="Path to the vllm CLI executable.",
    )
    parser.add_argument(
        "--clear-hf-cache-between-families",
        action="store_true",
        help="Clear HF hub cache whenever switching model repos or if free disk < 35 GiB.",
    )
    parser.add_argument("--concurrency", type=int, nargs="+", default=[2],
                        help="Concurrency levels to sweep per server launch, e.g. 2 4 8 16 32.")
    parser.add_argument("--input-len", type=int, default=1024, help="Random input tokens.")
    parser.add_argument("--output-len", type=int, default=256, help="Random output tokens.")
    parser.add_argument("--max-model-len", type=int, default=None,
                        help="Override --max-model-len for every phase (must be > input+output).")
    parser.add_argument("--max-num-seqs", type=int, default=None,
                        help="Override --max-num-seqs for every phase (>= max concurrency).")
    args = parser.parse_args()

    global CONCURRENCY_LEVELS, INPUT_LEN, OUTPUT_LEN
    CONCURRENCY_LEVELS = list(args.concurrency)
    INPUT_LEN = args.input_len
    OUTPUT_LEN = args.output_len
    overrides = {"--max-model-len": args.max_model_len, "--max-num-seqs": args.max_num_seqs}
    all_phases = [
        PhaseConfig(
            p.name, p.suite, p.model,
            _apply_overrides(p.server_args, overrides), p.env_overrides,
        )
        for p in all_phases
    ]

    results_dir = args.output_dir / "results"
    logs_dir = args.output_dir / "logs"
    results_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    if args.phases:
        selected = [p for p in all_phases if p.name in args.phases]
    elif args.suite == "all":
        selected = all_phases
    else:
        selected = [p for p in all_phases if p.suite == args.suite]

    summary: list[dict[str, object]] = []
    prev_model_family: str | None = None
    for phase in selected:
        model_family = phase.model.split("/")[-1].split("-")[0] + "-" + (
            phase.model.split("/")[-1].split("-")[1]
            if len(phase.model.split("/")[-1].split("-")) > 1
            else ""
        )
        free_gb = get_free_disk_gb(args.output_dir)
        switched_family = prev_model_family is not None and model_family != prev_model_family
        if free_gb < MIN_FREE_DISK_GB or (
            args.clear_hf_cache_between_families and switched_family
        ):
            print(
                f"[disk] Free disk={free_gb:.1f} GiB (switched_family={switched_family}); "
                "reclaiming HF cache before next phase.",
                flush=True,
            )
            clear_hf_hub_cache()
        prev_model_family = model_family

        summary.append(run_phase(phase, results_dir, logs_dir, args.vllm_bin))

    print("\n=== Colab L4 Benchmark Summary ===", flush=True)
    for item in summary:
        print(
            f"- {item['phase']} ({item['model']}): {item['status']} | "
            f"Peak VRAM: {item['peak_vram_mb']} MB | {item['elapsed_sec']}s | {item['reason']}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
