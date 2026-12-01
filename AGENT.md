# AGENT.md — Autonomous vLLM Benchmark & Optimization Runbook (Google Colab, NVIDIA L4 24 GB)

You are an autonomous coding agent running **inside a Google Colab notebook/terminal with a GPU runtime** (target: **L4, 24 GB VRAM, ~50 GB RAM, Ada SM89**). Your job:

1. Clone this repo and set up vLLM.
2. Benchmark **Qwen3.5-4B** and **Qwen3.5-9B** (plus optional Qwen3-8B) across a **concurrency sweep (2, 4, 8, 16, 32) with longer contexts**.
3. **Optimize** the serving configuration iteratively, re-benchmarking after each change.
4. Produce results, plots and a report, and commit them back to the repo.

Reference baseline: local RTX 4060 8 GB results in `benchmarks/BENCHMARK_REPORT.md` (Phase 5A AWQ-Marlin: ~79 tok/s at concurrency 2). Keep the metric definitions identical so results stay comparable.

---

## 0. Ground Rules (read first)

- **Never run two `vllm serve` instances at once.** One server, one GPU, port `8000`. Always kill the previous server and confirm VRAM < 500 MiB (`nvidia-smi`) before the next launch.
- **Run long jobs detached** (`nohup ... &` or `subprocess.Popen(start_new_session=True)`) writing to a log file, then poll the log. Colab cells/terminals can disconnect; a detached process survives.
- **Colab idle/timeout:** keep the runtime busy; poll logs at least every few minutes. Save results to disk after every phase, and copy to Google Drive (Section 9) so nothing is lost if the runtime is recycled.
- **Disk:** models are large (4B≈9 GB, 9B≈19 GB BF16, AWQ ≈ 5–8 GB). Check `df -h /content`; delete HF cache of finished models if free space < 35 GB.
- **No vision:** Qwen3.5 is multimodal. Always pass `--language-model-only` for Qwen3.5 models (saves VRAM and encoder-cache profiling).
- **Do not pass `--disable-hybrid-kv-cache-manager`** on Qwen3.5 (hybrid GatedDeltaNet + attention; it breaks).
- **`VLLM_ATTENTION_BACKEND` env var is removed** in recent vLLM. Use the CLI flag `--attention-backend {FLASH_ATTN,TRITON_ATTN,FLASHINFER}`.
- **On SM89 (L4), `--kv-cache-dtype fp8` supports only `TRITON_ATTN` and `FLASHINFER`** (not `FLASH_ATTN`).
- **Always set** `VLLM_NO_USAGE_STATS=1` and `VLLM_USE_FLASHINFER_SAMPLER=0` (avoids FlashInfer sampler JIT failures).
- On failure: read the tail of the server log first, classify (OOM / unsupported flag / timeout / crash), apply the fix table in Section 7, retry **once**, then record the failure and move on. Do not loop forever.
- Be honest in reports: record failures, partial results and caveats. Never fabricate numbers.

---

## 1. Environment Setup

```bash
# 1. Verify the runtime is a GPU runtime (Runtime > Change runtime type > L4)
nvidia-smi            # expect "NVIDIA L4", ~23 GB
free -h; df -h /content; nproc
python3 --version; nvcc --version; which uv || pip install -U uv

# 2. Clone
cd /content
git clone https://github.com/shahedmomenzadeh/qwen35-4B-local-bench.git
cd qwen35-4B-local-bench

# 3. Install vLLM (system python on Colab already has a matching torch/CUDA 13)
uv pip install --system vllm flashinfer-python
vllm --version
python3 -c "import torch, flashinfer; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), flashinfer.__version__)"
```

Notes:
- Installation may take 5–15 min and can disconnect the notebook websocket. Run it detached if needed:
  `nohup uv pip install --system vllm flashinfer-python > /content/install.log 2>&1 &` then `tail -f /content/install.log`.
- If the install replaces `torch` and breaks the Colab image, use a venv instead: `uv venv /content/venv --python 3.12 && source /content/venv/bin/activate && uv pip install vllm flashinfer-python matplotlib`.
- Optional Hugging Face auth for faster/unthrottled downloads: `export HF_TOKEN=...` (Colab Secrets). Models used here are public.
- Verify required flags exist: `vllm serve --help | grep -E "attention-backend|language-model-only|mamba-ssm-cache-dtype|kv-offloading-backend"`. If a flag is missing in this vLLM version, adapt (do not guess silently; log the adaptation).
- Save a hardware/software snapshot to `benchmarks/colab_l4/system_info.txt` (nvidia-smi, vllm version, torch, python, `free -h`, `df -h`).

Smoke test before the full run (~3 min): serve `Qwen/Qwen3.5-4B` with `--language-model-only --max-model-len 4096`, `curl http://127.0.0.1:8000/health` → 200, send one chat completion, kill server.

---

## 2. The Runner Script

`benchmarks/run_colab_l4.py` already implements: detached `vllm serve` in its own process group, `/health` polling (600 s timeout), 1 Hz peak-VRAM sampling (`nvidia-smi`), SIGTERM→SIGKILL cleanup with VRAM/port release checks, OOM retry (`--gpu-memory-utilization 0.80`, halved `--max-model-len`, `--max-num-seqs 8`), MTP fallback (3→2 speculative tokens), disk guard, and a **concurrency sweep** per server launch.

Key CLI flags:

| Flag | Meaning |
|---|---|
| `--suite {4b,large,all}` | Phase groups (`4b` = Qwen3.5-4B, `large` = Qwen3-8B + Qwen3.5-9B) |
| `--phases NAME ...` | Run an explicit subset |
| `--concurrency 2 4 8 16 32` | Sweep levels; one server launch, one `vllm bench serve` per level |
| `--input-len N` / `--output-len N` | Random-dataset token lengths |
| `--max-model-len N` | Override context window for all phases (must exceed input+output) |
| `--max-num-seqs N` | Override scheduler seqs (must be ≥ max concurrency) |
| `--output-dir DIR` | Default `/content/colab_l4` |
| `--clear-hf-cache-between-families` | Free disk when switching model repos |

Outputs per phase and concurrency level: `results/<phase>_c<conc>.json` (vLLM bench result) and `results/<phase>_meta.json` (status, peak VRAM, command, retries, errors); logs in `logs/<phase>.log`, `logs/<phase>_bench.log`.

If you need behavior the script lacks, **edit the script** (keep it deterministic and committed), don't run ad-hoc one-offs whose commands are not recorded.

---

## 3. Benchmark Matrix

### 3.1 Workloads (run every config on both)

| Workload | `--input-len` | `--output-len` | `--max-model-len` | Purpose |
|---|---|---|---|---|
| **W1 – baseline-compat** | 1024 | 256 | 16384 | Comparable to the local RTX 4060 numbers |
| **W2 – long context** | 8192 | 512 | 16384 | Prefill-heavy, KV-cache pressure |
| **W3 – very long (stretch)** | 16384 | 512 | 32768 | Only if memory allows; may reduce concurrency ceiling |

Concurrency sweep for each: **2, 4, 8, 16, 32** (`--max-num-seqs 32` or higher so vLLM can actually batch 32 requests). `vllm bench serve` uses `num_prompts = max(20, 4 × concurrency)` (set in the runner), so 32 → 128 prompts.

Example:
```bash
cd /content/qwen35-4B-local-bench
nohup python3 benchmarks/run_colab_l4.py --suite 4b \
  --concurrency 2 4 8 16 32 --input-len 1024 --output-len 256 \
  --max-model-len 16384 --max-num-seqs 32 \
  --output-dir /content/colab_l4/w1 > /content/w1_4b.log 2>&1 &
tail -f /content/w1_4b.log
```
Use a **separate `--output-dir` per workload** (`w1`, `w2`, `w3`, later `opt_*`) so results never overwrite each other.

### 3.2 Models & Phases

**Suite `4b` (Qwen3.5-4B)** — `phase0_bf16_baseline`, `phase1_naive_baseline`, `phase2_kv_fp8_prefix_chunked`, `phase3_fp8_mtp_spec`, `phase4_cpu_kv_offload`, `phase5a_awq_marlin_compile`, `phase5b_flashinfer`.

**Suite `large`** — Qwen3-8B (`Qwen/Qwen3-8B-AWQ`, `Qwen/Qwen3-8B` FP8 and BF16) and **Qwen3.5-9B** (`QuantTrio/Qwen3.5-9B-AWQ`, `Qwen/Qwen3.5-9B` FP8, FP8+MTP). There is no 6B/8B Qwen3.5; 9B is the next size up from 4B. Verify repo IDs exist before launching: `python3 -c "from huggingface_hub import HfApi; print(HfApi().model_info('Qwen/Qwen3.5-9B').id)"`.

Order of execution (cheapest information first):
1. Smoke test.
2. W1 on `4b` suite at concurrency 2 only (sanity vs. local results).
3. W1 sweep (2–32) on `4b`.
4. W1 sweep on 9B phases (`qwen35_9b_awq_marlin`, `qwen35_9b_fp8`, `qwen35_9b_fp8_mtp`) and, optionally, Qwen3-8B phases.
5. W2 sweep on the best 2–3 configs per model (not all phases — time/compute budget).
6. W3 on the single best config per model.
7. Optimization loop (Section 4).

Delete each model's HF cache after its last phase if disk is tight.

---

## 4. Optimization Loop (the main goal)

Objective, in priority order, per model and workload:
1. **Highest output throughput (tok/s) at concurrency 16 and 32** without errors.
2. Acceptable latency: **P99 TTFT ≤ 10 s** and **mean TPOT ≤ 60 ms** at concurrency 8.
3. No failed/partial concurrency levels, stable peak VRAM ≤ ~21.5 GB (leave headroom).

Procedure — change **one variable at a time**, name each experiment (`opt01_...`), keep everything else fixed, and write the hypothesis and outcome to `benchmarks/colab_l4/OPTIMIZATION_LOG.md` (table: id, change, hypothesis, throughput c8/c16/c32, P99 TTFT, VRAM, keep/revert).

Candidate knobs (try roughly in this order; add your own with justification):

1. **Quantization / dtype:** BF16 vs FP8 (`--quantization fp8`) vs AWQ-Marlin (`awq_marlin`). On L4 (no native FP8 tensor-core GEMM advantage on SM89 for all kernels) measure rather than assume.
2. **KV cache dtype:** `auto` vs `fp8` (doubles KV capacity; needs `TRITON_ATTN`/`FLASHINFER`). Check accuracy side effects only by sanity prompt, note as caveat.
3. **Attention backend:** `FLASH_ATTN` (bf16 KV only) vs `TRITON_ATTN` vs `FLASHINFER`.
4. **Batching:** `--max-num-seqs` (32, 48, 64), `--max-num-batched-tokens` (2048, 4096, 8192, 16384), `--enable-chunked-prefill` on/off. Larger batched-token budgets help long-context prefill; smaller ones protect TPOT.
5. **GPU memory:** `--gpu-memory-utilization` 0.85 → 0.90 → 0.92 (stop when startup fails or VRAM spikes cause OOM during bench).
6. **CUDA graphs / compile:** default vs `--enforce-eager` vs `--max-cudagraph-capture-size 64`; `-O2/-O3` or `--compilation-config` if available in this version (check `vllm serve --help`).
7. **Prefix caching:** on/off (random dataset has no shared prefixes, so expect ~no gain; the benefit appears with shared system prompts — optionally add a shared-prefix workload with `--dataset-name prefix_repetition` if available).
8. **Speculative decoding (MTP):** `num_speculative_tokens` 1/2/3 and on/off. On `random` data acceptance is ~8 % so MTP is expected to **hurt**; do not conclude it is bad for real text. Optionally evaluate with a realistic dataset (`--dataset-name sharegpt` with a ShareGPT JSON, or `hf` datasets) and report both.
9. **CPU KV offload:** `--kv-offloading-backend native --kv-offloading-size 8..24` (L4 hosts have ~50 GB RAM). Helps only when GPU KV capacity is the bottleneck (very long context × high concurrency, W3).
10. **Mamba/SSM cache dtype:** `--mamba-ssm-cache-dtype float16` vs `float32`/`auto`.
11. **Scheduling policy:** `--scheduling-policy`, `--async-scheduling` if present.
12. **Tensor/ops env knobs** (only if documented in `vllm serve --help`/docs of the installed version).

Stop conditions: after 3 consecutive experiments with < 2 % throughput gain at c16/c32, or after ~40 total experiments, or when Colab compute budget (`colab` units / session time) is nearly exhausted. Then lock the **winner per (model, workload)** and re-run it **3 times** to report mean ± std (throughput, mean/P99 TTFT, TPOT).

Reproducibility: each experiment's exact `vllm serve` command is stored in `results/<phase>_meta.json`. Add optimization phases as new `PhaseConfig` entries in `run_colab_l4.py` (e.g. `opt01_...`) so they are re-runnable with `--phases`.

---

## 5. Metrics to Collect & Report

From each `*.json` bench result: `output_throughput`, `total_token_throughput`, `request_throughput`, `mean_ttft_ms`, `median_ttft_ms`, `p99_ttft_ms`, `mean_tpot_ms`, `p99_tpot_ms`, `mean_itl_ms`, `p99_itl_ms`, `completed`, `failed` (if present). From meta: `peak_vram_mb`, `status`, retries, `elapsed_sec`.

Derived: throughput **scaling efficiency** = `tput(c) / (c × tput(2)/2)`; **saturation point** = smallest concurrency where tput gain to next level < 10 %; **per-stream tok/s** = `tput / c`.

A level counts as valid only if all requests completed. Mark partial/failed levels explicitly (do not drop them silently).

---

## 6. Plots & Report (generate on Colab, commit to repo)

Create `benchmarks/plot_colab_l4.py` and `benchmarks/parse_colab_l4.py` (the local `plot_results.py`/`parse_results.py` are good style references: matplotlib `Agg`, 200 DPI, **unlink an existing PNG before `savefig`**). Produce under `benchmarks/colab_l4/plots/`:

1. `throughput_vs_concurrency_<model>_<workload>.png` — lines per config (x = 2,4,8,16,32; y = output tok/s).
2. `latency_vs_concurrency_<model>_<workload>.png` — mean/P99 TTFT and mean TPOT vs concurrency (log-y if needed).
3. `vram_by_config.png` — peak VRAM per config with the 23 GB line.
4. `model_scaling_4b_vs_9b.png` — best config of each model across concurrency.
5. `context_scaling.png` — W1 vs W2 vs W3 throughput/TTFT at fixed concurrency.
6. `optimization_progress.png` — throughput at c16/c32 over the optimization experiments.
7. `l4_vs_rtx4060.png` — Colab L4 vs local RTX 4060 8 GB for the shared W1 / concurrency-2 configs (read local numbers from `benchmarks/results/*.json`).

Write `benchmarks/colab_l4/COLAB_L4_REPORT.md` with: hardware/software table, methodology (workloads, concurrency, prompts per level, random-token caveat), results tables per model/workload/concurrency, the optimization log summary, winner configs with the **exact `vllm serve` command**, failures/OOMs/warnings found in logs, L4-vs-4060 comparison, and honest limitations (random tokens → MTP/prefix-cache not representative, single run vs 3-run mean, Colab noisy neighbors).

Update the root `README.md` with a short "Colab L4 results" section linking to the report and embedding 2–3 key plots.

---

## 7. Troubleshooting Table

| Symptom (grep the server log) | Fix |
|---|---|
| `CUDA out of memory` / `No available memory for the cache blocks` | Lower `--gpu-memory-utilization` (0.80), halve `--max-model-len`, lower `--max-num-seqs`; use `--kv-cache-dtype fp8`; for 9B BF16 prefer FP8/AWQ (BF16 9B ≈ 19 GB leaves little KV) |
| `exceeds available mamba cache blocks` / hybrid cache errors | Lower `--max-num-seqs`, use `--mamba-ssm-cache-dtype float16`; never disable the hybrid KV manager |
| `fp8 kv cache ... not supported with FLASH_ATTN` | Use `--attention-backend TRITON_ATTN` or `FLASHINFER` |
| FlashInfer JIT / `nvcc` / `cuda_toolkit.h` incompatibility | Keep `VLLM_USE_FLASHINFER_SAMPLER=0`; for the FlashInfer backend ensure `nvcc --version` ≈ `torch.version.cuda` (13.0); if still failing, log it and skip the FlashInfer phase |
| `unrecognized arguments: --some-flag` | Flag renamed/removed in this vLLM version: check `vllm serve --help`, adapt, note it |
| Startup timeout (> 600 s) on first run | Model download/compile; check log tail, raise `STARTUP_TIMEOUT_SEC` in the runner once; do not retry more than once |
| `Address already in use` | A stale server exists: `pkill -f "vllm serve"; sleep 5; nvidia-smi` |
| Benchmark `failed` requests / `ConnectionError` at high concurrency | Increase `--max-num-seqs` ≥ concurrency, check server log for OOM mid-run, reduce `--max-model-len` |
| Notebook websocket lost | Server/benchmark keeps running if detached; re-attach by `tail`-ing the log files |
| MTP errors | Fall back to `num_speculative_tokens` 2 then 1; MTP only for models with an MTP head (`Qwen3.5-*`) |

---

## 8. Time/Compute Budget Guidance

- Smoke + W1 on 4B (7 phases × 5 levels): budget ≈ 60–90 min. 9B phases: ≈ 45 min per workload.
- Prioritize: W1 4B → W1 9B → W2 winners → optimization loop → W3 → report. Commit after every milestone (Section 9) so partial work survives a runtime reset.
- If compute is limited, skip `phase0_bf16_baseline`, `phase4_cpu_kv_offload` and Qwen3-8B first.

---

## 9. Persisting & Publishing Results

Commit often, from the cloned repo on Colab:

```bash
cd /content/qwen35-4B-local-bench
git config user.name  "colab-agent"
git config user.email "colab-agent@users.noreply.github.com"
mkdir -p benchmarks/colab_l4
cp -r /content/colab_l4/* benchmarks/colab_l4/        # results/, logs/, system_info.txt per workload dir
git add AGENT.md README.md benchmarks/
git commit -m "Colab L4: <what finished>"
git push origin main     # requires a GitHub token, see below
```

- **GitHub auth on Colab:** use a fine-grained PAT with `contents:write` stored in Colab Secrets (`GITHUB_TOKEN`), then `git remote set-url origin https://x-access-token:$GITHUB_TOKEN@github.com/shahedmomenzadeh/qwen35-4B-local-bench.git`. **Never print or commit the token.** If no token is available, do not fail: zip results (`zip -r colab_l4_results.zip benchmarks/colab_l4`) and tell the user where the file is (download via Colab Files pane or copy to Drive with `from google.colab import drive; drive.mount('/content/drive')`).
- Keep committed logs small: do not commit model weights, HF caches, or files > 20 MB. Trim server logs to the last ~2000 lines if huge.
- Commit message style: `Colab L4: 4B concurrency sweep W1`, `Colab L4: optimization experiments opt01-opt12`, `Colab L4: final report & plots`.

---

## 10. Definition of Done

- [ ] `benchmarks/colab_l4/system_info.txt` committed.
- [ ] W1 concurrency sweep (2, 4, 8, 16, 32) for Qwen3.5-4B and Qwen3.5-9B on at least AWQ-Marlin and FP8 configs.
- [ ] W2 (8192-token inputs) sweep for the best configs of each model; W3 attempted (or documented as infeasible with the error).
- [ ] `OPTIMIZATION_LOG.md` with ≥ 10 single-variable experiments, hypotheses and keep/revert decisions.
- [ ] Winner per model/workload re-run 3× with mean ± std.
- [ ] All plots in Section 6 and `COLAB_L4_REPORT.md` generated, README updated.
- [ ] Everything committed and pushed (or zipped with clear instructions if push is impossible).
- [ ] **No `vllm serve` process left running; GPU VRAM back to ~0.** Final message summarizes winners (exact commands), headline numbers, failures, and caveats.
