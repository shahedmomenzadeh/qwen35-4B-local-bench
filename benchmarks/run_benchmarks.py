#!/usr/bin/env python3
"""Hardware-calibrated vLLM benchmarking runner for Qwen3.5-4B on RTX 4060 8GB (WSL2)."""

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

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BENCHMARKS_DIR = PROJECT_ROOT / "benchmarks"
RESULTS_DIR = BENCHMARKS_DIR / "results"
LOGS_DIR = BENCHMARKS_DIR / "logs"
CACHE_ROOT = PROJECT_ROOT / ".cache"
VENV_BIN = PROJECT_ROOT / ".venv" / "bin"
VLLM_BIN = str(VENV_BIN / "vllm")
CU13_DIR = PROJECT_ROOT / ".venv" / "lib" / "python3.12" / "site-packages" / "nvidia" / "cu13"
CUDA_SHIM_DIR = CACHE_ROOT / "cuda-home"

HOST = "127.0.0.1"
PORT = 8000
HEALTH_URL = f"http://{HOST}:{PORT}/health"
STARTUP_TIMEOUT_SEC = 1800
HEALTH_POLL_SEC = 5
BENCHMARK_TIMEOUT_SEC = 900


@dataclass(frozen=True)
class PhaseConfig:
    """Configuration for a single benchmark phase."""

    name: str
    model: str
    server_args: list[str]
    env_overrides: dict[str, str] = field(default_factory=dict)


def ensure_cuda_home_shim() -> Path:
    """Create a local CUDA_HOME shim inside .cache/cuda-home for FlashInfer JIT."""
    CUDA_SHIM_DIR.mkdir(parents=True, exist_ok=True)
    for subdir in ("bin", "include", "nvvm", "cccl"):
        src = CU13_DIR / subdir
        dst = CUDA_SHIM_DIR / subdir
        if not src.exists():
            continue
        if dst.is_symlink():
            if dst.resolve() != src.resolve():
                dst.unlink()
                dst.symlink_to(src)
        elif not dst.exists():
            dst.symlink_to(src)

    lib64_dir = CUDA_SHIM_DIR / "lib64"
    lib64_dir.mkdir(parents=True, exist_ok=True)

    copies: list[tuple[Path, list[str]]] = [
        (CU13_DIR / "lib" / "libcudart.so.13", ["libcudart.so", "libcudart.so.13"]),
        (Path("/usr/lib/wsl/lib/libcuda.so"), ["libcuda.so", "libcuda.so.1"]),
    ]
    for src_file, target_names in copies:
        if not src_file.exists():
            continue
        for name in target_names:
            dst_file = lib64_dir / name
            if not dst_file.exists() or dst_file.stat().st_size != src_file.stat().st_size:
                shutil.copy2(src_file, dst_file)

    return CUDA_SHIM_DIR


def build_phases() -> list[PhaseConfig]:
    """Build the redesigned 6-phase benchmark matrix calibrated for 8GB VRAM / WSL2."""
    cuda_shim = ensure_cuda_home_shim()
    existing_ld = os.environ.get("LD_LIBRARY_PATH", "")
    ld_prefix = f"{cuda_shim / 'lib64'}:/usr/lib/wsl/lib"
    flashinfer_ld = f"{ld_prefix}:{existing_ld}" if existing_ld else ld_prefix

    phase5a_args = [
        "--quantization",
        "awq_marlin",
        "--attention-backend",
        "TRITON_ATTN",
        "--no-enable-extensible-kv-cache",
        "--gpu-memory-utilization",
        "0.80",
        "--kv-cache-memory-bytes",
        "1073741824",
        "--max-model-len",
        "8192",
        "--max-num-seqs",
        "8",
        "--max-num-batched-tokens",
        "2048",
        "--max-cudagraph-capture-size",
        "16",
        "--kv-cache-dtype",
        "fp8",
        "--mamba-ssm-cache-dtype",
        "float16",
        "--enable-prefix-caching",
        "--enable-chunked-prefill",
    ]
    phase5b_args = [
        "FLASHINFER" if arg == "TRITON_ATTN" else arg for arg in phase5a_args
    ]

    return [
        PhaseConfig(
            name="phase1_naive_baseline",
            model="QuantTrio/Qwen3.5-4B-AWQ",
            server_args=[
                "--quantization",
                "awq",
                "--attention-backend",
                "FLASH_ATTN",
                "--no-enable-extensible-kv-cache",
                "--gpu-memory-utilization",
                "0.80",
                "--kv-cache-memory-bytes",
                "1073741824",
                "--max-model-len",
                "4096",
                "--max-num-seqs",
                "4",
                "--max-num-batched-tokens",
                "2048",
                "--no-enable-prefix-caching",
                "--enforce-eager",
            ],
        ),
        PhaseConfig(
            name="phase2_kv_fp8_prefix_chunked",
            model="QuantTrio/Qwen3.5-4B-AWQ",
            server_args=[
                "--quantization",
                "awq",
                "--attention-backend",
                "TRITON_ATTN",
                "--no-enable-extensible-kv-cache",
                "--gpu-memory-utilization",
                "0.80",
                "--kv-cache-memory-bytes",
                "1073741824",
                "--max-model-len",
                "8192",
                "--max-num-seqs",
                "8",
                "--max-num-batched-tokens",
                "2048",
                "--kv-cache-dtype",
                "fp8",
                "--mamba-ssm-cache-dtype",
                "float16",
                "--enable-prefix-caching",
                "--enable-chunked-prefill",
                "--enforce-eager",
            ],
        ),
        PhaseConfig(
            name="phase3_fp8_mtp_spec",
            model="Qwen/Qwen3.5-4B",
            server_args=[
                "--quantization",
                "fp8",
                "--attention-backend",
                "TRITON_ATTN",
                "--no-enable-extensible-kv-cache",
                "--gpu-memory-utilization",
                "0.80",
                "--kv-cache-memory-bytes",
                "858993459",
                "--max-model-len",
                "8192",
                "--max-num-seqs",
                "4",
                "--max-num-batched-tokens",
                "2048",
                "--max-cudagraph-capture-size",
                "8",
                "--kv-cache-dtype",
                "fp8",
                "--mamba-ssm-cache-dtype",
                "float16",
                "--enable-prefix-caching",
                "--speculative-config",
                '{"method": "mtp", "num_speculative_tokens": 2}',
            ],
        ),
        PhaseConfig(
            name="phase4_cpu_kv_offload",
            model="QuantTrio/Qwen3.5-4B-AWQ",
            server_args=[
                "--quantization",
                "awq",
                "--attention-backend",
                "TRITON_ATTN",
                "--no-enable-extensible-kv-cache",
                "--gpu-memory-utilization",
                "0.80",
                "--kv-cache-memory-bytes",
                "1073741824",
                "--max-model-len",
                "8192",
                "--max-num-seqs",
                "8",
                "--max-num-batched-tokens",
                "2048",
                "--max-cudagraph-capture-size",
                "16",
                "--kv-cache-dtype",
                "fp8",
                "--mamba-ssm-cache-dtype",
                "float16",
                "--enable-prefix-caching",
                "--kv-offloading-backend",
                "native",
                "--kv-offloading-size",
                "2",
            ],
        ),
        PhaseConfig(
            name="phase5a_awq_marlin_compile",
            model="QuantTrio/Qwen3.5-4B-AWQ",
            server_args=phase5a_args,
        ),
        PhaseConfig(
            name="phase5b_flashinfer",
            model="QuantTrio/Qwen3.5-4B-AWQ",
            server_args=phase5b_args,
            env_overrides={
                "CUDA_HOME": str(cuda_shim),
                "FLASHINFER_EXTRA_CUDAFLAGS": (
                    "-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK -allow-unsupported-compiler"
                ),
                "LD_LIBRARY_PATH": flashinfer_ld,
            },
        ),
    ]


def build_env(extra_env: dict[str, str] | None = None) -> dict[str, str]:
    """Build subprocess environment with all caches pinned inside PROJECT_ROOT."""
    env = os.environ.copy()
    env.update(
        {
            "UV_CACHE_DIR": str(CACHE_ROOT / "uv"),
            "UV_PYTHON_INSTALL_DIR": str(CACHE_ROOT / "uv-python"),
            "UV_LINK_MODE": "copy",
            "HF_HOME": str(CACHE_ROOT / "huggingface"),
            "VLLM_CACHE_ROOT": str(CACHE_ROOT / "vllm"),
            "TORCH_HOME": str(CACHE_ROOT / "torch"),
            "TORCHINDUCTOR_CACHE_DIR": str(CACHE_ROOT / "torch" / "inductor"),
            "TRITON_CACHE_DIR": str(CACHE_ROOT / "triton"),
            "FLASHINFER_WORKSPACE_BASE": str(CACHE_ROOT / "flashinfer"),
            "XDG_CACHE_HOME": str(CACHE_ROOT / "xdg"),
            "VLLM_CONFIG_ROOT": str(CACHE_ROOT / "vllm-config"),
            "VLLM_NO_USAGE_STATS": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "VLLM_USE_FLASHINFER_SAMPLER": "0",
            "PYTHONUNBUFFERED": "1",
            "PATH": f"{VENV_BIN}:{env.get('PATH', '')}",
        }
    )
    if extra_env:
        env.update(extra_env)
    if env.get("CUDA_HOME"):
        env["PATH"] = f"{Path(env['CUDA_HOME']) / 'bin'}:{env['PATH']}"
    return env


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
        pids: list[int] = []
        for line in res.stdout.splitlines():
            line = line.strip()
            if line.isdigit():
                pids.append(int(line))
        return pids
    except Exception:
        return []


def wait_for_gpu_release(timeout_sec: int = 30) -> None:
    """Wait until no compute processes remain on the GPU and VRAM drops."""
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
        if vram is not None:
            if self.peak_mb is None or vram > self.peak_mb:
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
        wait_for_port_free(timeout_sec=15)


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


def _remove_flag_with_value(args: list[str], flag: str) -> list[str]:
    """Remove a `--flag value` pair if present."""
    out: list[str] = []
    skip_next = False
    for tok in args:
        if skip_next:
            skip_next = False
            continue
        if tok == flag:
            skip_next = True
            continue
        out.append(tok)
    return out


def make_oom_args(server_args: list[str]) -> list[str]:
    """Reduce KV/activation memory footprint cleanly under fixed KV cache sizing."""
    new_args = list(server_args)
    if "--max-model-len" in new_args:
        idx = new_args.index("--max-model-len")
        if idx + 1 < len(new_args):
            try:
                halved = max(2048, int(new_args[idx + 1]) // 2)
                new_args[idx + 1] = str(halved)
            except ValueError:
                pass
    new_args = _set_flag_value(new_args, "--kv-cache-memory-bytes", "644245094")
    new_args = _set_flag_value(new_args, "--gpu-memory-utilization", "0.75")
    new_args = _set_flag_value(new_args, "--max-num-seqs", "2")
    new_args = _set_flag_value(new_args, "--max-num-batched-tokens", "1536")
    new_args = _remove_flag_with_value(new_args, "--max-cudagraph-capture-size")
    if "--enforce-eager" not in new_args:
        new_args.append("--enforce-eager")
    return new_args


def make_phase3_fallback_args(server_args: list[str]) -> list[str]:
    """Fallback arguments for Phase 3 MTP if 2-token MTP or CUDA graphs fail."""
    new_args = _set_flag_value(server_args, "--max-model-len", "4096")
    new_args = _set_flag_value(new_args, "--kv-cache-memory-bytes", "644245094")
    new_args = _set_flag_value(
        new_args,
        "--speculative-config",
        '{"method": "mtp", "num_speculative_tokens": 1}',
    )
    new_args = _remove_flag_with_value(new_args, "--max-cudagraph-capture-size")
    if "--enforce-eager" not in new_args:
        new_args.append("--enforce-eager")
    return new_args


def make_phase4_fallback_args(server_args: list[str]) -> list[str]:
    """Fallback arguments for Phase 4 SimpleCPUOffloadConnector with 1 GiB CPU buffer."""
    return _set_flag_value(server_args, "--kv-offloading-size", "1")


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
        VLLM_BIN,
        "serve",
        phase.model,
        "--host",
        HOST,
        "--port",
        str(PORT),
        "--language-model-only",
        *server_args,
    ]
    bench_cmd = [
        VLLM_BIN,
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
        "1024",
        "--random-output-len",
        "256",
        "--num-prompts",
        "20",
        "--max-concurrency",
        "2",
        "--percentile-metrics",
        "ttft,tpot,itl",
        "--save-result",
        "--result-dir",
        str(RESULTS_DIR),
        "--result-filename",
        f"{phase.name}.json",
        "--metadata",
        f"phase={phase.name}",
    ]

    proc: subprocess.Popen[str] | None = None
    sampler: VRAMSampler | None = None
    bench_rc: int | None = None
    reason = ""
    success = False

    with open(server_log_path, "w", encoding="utf-8") as srv_log_file:
        srv_log_file.write(f"# Command: {' '.join(server_cmd)}\n")
        srv_log_file.write(f"# Env overrides: {json.dumps(env_overrides)}\n\n")
        srv_log_file.flush()

        try:
            proc = subprocess.Popen(
                server_cmd,
                cwd=str(PROJECT_ROOT),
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
                try:
                    bench_res = subprocess.run(
                        bench_cmd,
                        cwd=str(PROJECT_ROOT),
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=BENCHMARK_TIMEOUT_SEC,
                    )
                    bench_rc = bench_res.returncode
                    bench_log_path.write_text(
                        f"# Command: {' '.join(bench_cmd)}\n\n"
                        f"--- STDOUT ---\n{bench_res.stdout}\n"
                        f"--- STDERR ---\n{bench_res.stderr}\n",
                        encoding="utf-8",
                    )
                    if bench_rc == 0:
                        success = True
                        reason = "OK"
                    else:
                        reason = f"vllm bench serve exited with code {bench_rc}"
                except subprocess.TimeoutExpired:
                    reason = f"vllm bench serve timed out after {BENCHMARK_TIMEOUT_SEC}s"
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


def run_phase(phase: PhaseConfig) -> dict[str, object]:
    """Run a phase with phase-specific and OOM fallback logic, and save metadata."""
    print(f"\n=== Starting {phase.name} ({phase.model}) ===", flush=True)
    start_time = time.monotonic()

    result_file = RESULTS_DIR / f"{phase.name}.json"
    if result_file.exists():
        result_file.unlink()

    server_log = LOGS_DIR / f"{phase.name}.log"
    bench_log = LOGS_DIR / f"{phase.name}_bench.log"
    current_args = list(phase.server_args)
    current_env = dict(phase.env_overrides)

    spec_retry = False
    offload_retry = False
    oom_retry = False

    attempt = run_attempt(phase, current_args, current_env, server_log, bench_log)

    if not attempt["success"] and phase.name == "phase3_fp8_mtp_spec":
        print(
            f"[{phase.name}] Startup/benchmark failed; retrying with --max-model-len 4096, "
            "num_speculative_tokens=1, and --enforce-eager",
            flush=True,
        )
        spec_retry = True
        current_args = make_phase3_fallback_args(current_args)
        attempt = run_attempt(
            phase,
            current_args,
            current_env,
            LOGS_DIR / f"{phase.name}_spec_retry.log",
            LOGS_DIR / f"{phase.name}_spec_retry_bench.log",
        )

    if not attempt["success"] and phase.name == "phase4_cpu_kv_offload":
        print(
            f"[{phase.name}] OffloadingConnector failed; retrying with "
            "VLLM_USE_SIMPLE_KV_OFFLOAD=1 and --kv-offloading-size 1",
            flush=True,
        )
        offload_retry = True
        current_args = make_phase4_fallback_args(current_args)
        current_env["VLLM_USE_SIMPLE_KV_OFFLOAD"] = "1"
        attempt = run_attempt(
            phase,
            current_args,
            current_env,
            LOGS_DIR / f"{phase.name}_offload_retry.log",
            LOGS_DIR / f"{phase.name}_offload_retry_bench.log",
        )

    if not attempt["success"] and attempt["oom"]:
        print(
            f"[{phase.name}] OOM detected; retrying with halved --max-model-len, "
            "--max-num-seqs 2, --max-num-batched-tokens 1536, --enforce-eager",
            flush=True,
        )
        oom_retry = True
        current_args = make_oom_args(current_args)
        attempt = run_attempt(
            phase,
            current_args,
            current_env,
            LOGS_DIR / f"{phase.name}_oom_retry.log",
            LOGS_DIR / f"{phase.name}_oom_retry_bench.log",
        )

    if attempt["success"]:
        if oom_retry:
            status = "SUCCESS (OOM Retry)"
        elif spec_retry:
            status = "SUCCESS (MTP Fallback)"
        elif offload_retry:
            status = "SUCCESS (SimpleOffload Fallback)"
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
        "model": phase.model,
        "status": status,
        "peak_vram_mb": attempt["peak_vram_mb"],
        "oom_retry": oom_retry,
        "spec_retry": spec_retry,
        "offload_retry": offload_retry,
        "reason": attempt["reason"],
        "error_summary": attempt.get("error_summary", ""),
        "command": attempt.get("command", []),
        "env_overrides": current_env,
        "duration_sec": duration_sec,
    }
    meta_path = RESULTS_DIR / f"{phase.name}_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"=== Finished {phase.name}: status={status}, peak_vram_mb={meta['peak_vram_mb']}, "
        f"duration={duration_sec}s ===",
        flush=True,
    )
    return meta


def main() -> int:
    phases = build_phases()
    parser = argparse.ArgumentParser(description="Run hardware-calibrated vLLM Qwen3.5-4B benchmarks.")
    parser.add_argument(
        "--phases",
        nargs="+",
        choices=[p.name for p in phases],
        default=[p.name for p in phases],
        help="Subset of phases to run (default: all phases in order).",
    )
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    selected = [p for p in phases if p.name in args.phases]
    summary = [run_phase(phase) for phase in selected]

    print("\n=== Benchmark Run Summary ===", flush=True)
    for item in summary:
        print(
            f"- {item['phase']}: {item['status']} | Peak VRAM: {item['peak_vram_mb']} MB | {item['reason']}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
