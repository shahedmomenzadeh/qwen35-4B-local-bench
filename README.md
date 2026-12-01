# Qwen3.5-4B Local vLLM Benchmark (RTX 4060 8GB Laptop, WSL2)

Systematic, self-contained vLLM (`0.34.0`) serving benchmark of **Qwen3.5-4B** (`QuantTrio/Qwen3.5-4B-AWQ` and `Qwen/Qwen3.5-4B`) on an **NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM, Ada Lovelace SM89)** under **WSL2**, managed entirely with `uv` inside this project directory.

---

## Hardware & Software Environment

| Component | Specification |
| --- | --- |
| **GPU** | NVIDIA GeForce RTX 4060 Laptop GPU (8188 MiB total VRAM, `6.88 GiB` free in WSL2) |
| **Driver / CUDA** | NVIDIA Driver `596.21` / `595.58.04`, CUDA `13.2` (PyTorch `2.14.0+cu130`) |
| **System RAM / CPU** | `7.6 GiB` WSL2 RAM + `2.0 GiB` swap, `16` vCPUs |
| **Inference Engine** | `vllm 0.34.0` (V1 engine), `flashinfer-python 0.7.3`, `triton 3.8.0` |
| **Workload** | `vllm bench serve` — `20` random prompts, `1024` input → `256` output tokens, `max_concurrency=2` |

*(Full hardware output is recorded in [`benchmarks/system_info.txt`](benchmarks/system_info.txt).)*

---

## Benchmark Results

All 6 optimization phases ran in text-only mode (`--language-model-only`) and completed with **20/20 successful requests** and **0 errors**.

| Phase | Status | Peak VRAM (MB) | Output Throughput (tok/s) | Mean TTFT (ms) | P99 TTFT (ms) | Mean ITL (ms) | Mean TPOT (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Phase 1:** Naive Baseline (INT4 AWQ + Eager + FlashAttn) | SUCCESS | 6402 | 70.73 | 557.05 | 1362.60 | 26.20 | 26.20 |
| **Phase 2:** FP8 KV + FP16 SSM + Prefix + Chunked (Triton) | SUCCESS | 6416 | 63.43 | 835.26 | 3227.45 | 28.38 | 28.38 |
| **Phase 3:** Native FP8 + MTP Speculative Decoding (Triton) | SUCCESS | **6262** | 59.04 | **423.09** | 1274.63 | 36.05 | 31.19 |
| **Phase 4:** Native CPU KV Cache Offloading (2 GiB) | SUCCESS | 6554 | 78.82 | 676.17 | 939.10 | **22.82** | **22.82** |
| **Phase 5A:** AWQ Marlin + CUDA Graphs (Triton) | SUCCESS | 6554 | **79.43** | 597.35 | 845.58 | 22.93 | 22.93 |
| **Phase 5B:** AWQ Marlin + CUDA Graphs (FlashInfer) | SUCCESS | 6990 | 79.31 | 589.38 | **823.00** | 23.00 | 23.00 |

### Speedup vs Phase 1 (Naive Baseline)

| Phase | Output Throughput vs P1 | Mean TTFT vs P1 | P99 TTFT vs P1 | Mean TPOT vs P1 |
| --- | --- | --- | --- | --- |
| **Phase 2** (FP8 KV + Prefix + Chunked, Eager) | -10.3% (slower) | +49.9% (slower) | +136.9% (slower) | +8.3% (slower) |
| **Phase 3** (Native FP8 + MTP, Graphs) | -16.5% (slower) | **-24.0% (faster)** | -6.5% (faster) | +19.0% (slower) |
| **Phase 4** (Native CPU KV Offload 2 GiB, Graphs) | +11.4% (faster) | +21.4% (slower) | -31.1% (faster) | **-12.9% (faster)** |
| **Phase 5A** (AWQ Marlin + CUDA Graphs, Triton) | **+12.3% (faster)** | +7.2% (slower) | -37.9% (faster) | -12.5% (faster) |
| **Phase 5B** (AWQ Marlin + CUDA Graphs, FlashInfer) | +12.1% (faster) | +5.8% (slower) | **-39.6% (faster)** | -12.2% (faster) |

---

## Performance Plots

### Throughput & Peak VRAM
![Throughput & Peak VRAM Comparison](benchmarks/plots/throughput_and_vram.png)

### TTFT, TPOT & ITL Latencies
![TTFT, TPOT & ITL Latency Comparison](benchmarks/plots/ttft_tpot_itl_latency.png)

### Relative Speedup vs Phase 1
![Relative Speedup vs Phase 1 Naive Baseline](benchmarks/plots/relative_speedup_vs_phase1.png)

### Per-Request End-to-End Latency Distribution
![Per-Request End-to-End Latency Distribution](benchmarks/plots/request_latency_distribution.png)

---

## Why Standard 8 GB Configs OOM & How This Benchmark Solves It

1. **Windows WDDM Host VRAM Overhead:** Under WSL2, `1.12 GiB` is held by Windows display/desktop processes, leaving `6.88 GiB / 8.00 GiB` free at engine startup.
2. **vLLM `0.34.0` `ExtensibleKVCache` `1.00 GiB` Margin Floor:** By default, `ExtensibleKVCache` reserves `KV_CACHE_MARGIN_FLOOR_BYTES = 1.00 GiB` plus `~0.79 GiB` of PyTorch reservation growth, leaving only `0.09 GiB` for KV cache after `4.93 GiB` weights. Passing `--no-enable-extensible-kv-cache --gpu-memory-utilization 0.80 --kv-cache-memory-bytes 1073741824` (`0.80 GiB` for Phase 3 MTP) allocates a deterministic `1.00 GiB` KV/Mamba pool while leaving `~0.90 GiB` for activations and CUDA graphs.
3. **Multimodal + Hybrid Architecture Footprint:** `Qwen3.5-4B` is a multimodal hybrid model (24 GatedDeltaNet linear-attention layers + 8 GQA attention layers + 24-layer ViT). Passing `--language-model-only` saves `~1.8 GiB` by skipping the vision encoder and 16k encoder cache, and `--kv-cache-dtype fp8 --mamba-ssm-cache-dtype float16` halves the hybrid KV/state cache footprint.
4. **Concurrency & CUDA Graph Sizing:** Default `max_num_seqs=256` exceeds available hybrid Mamba blocks (`81`). Capping `--max-num-seqs 4`/`8` and `--max-cudagraph-capture-size 8`/`16` fits CUDA graphs cleanly and collapses per-request latency variance (`std ~0.07s`).
5. **FlashInfer JIT in `.venv` (Phase 5B):** `run_benchmarks.py` builds a local `.cache/cuda-home` shim combining `nvidia-cuda-nvcc` (`13.5`) with `libcudart.so.13` and WSL2's `libcuda.so`, plus `FLASHINFER_EXTRA_CUDAFLAGS="-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK -allow-unsupported-compiler"`.

---

## Winning Configuration

**Phase 5A: AWQ Marlin + CUDA Graphs (`TRITON_ATTN`)** delivers the highest throughput (**`79.43 tok/s`**), `22.93 ms` mean TPOT, `845.58 ms` P99 TTFT, and `491 MB` of VRAM headroom (`6554 MB` / `7045 MB` free):

```bash
source env.sh
.venv/bin/vllm serve QuantTrio/Qwen3.5-4B-AWQ \
  --host 127.0.0.1 \
  --port 8000 \
  --language-model-only \
  --quantization awq_marlin \
  --attention-backend TRITON_ATTN \
  --no-enable-extensible-kv-cache \
  --gpu-memory-utilization 0.80 \
  --kv-cache-memory-bytes 1073741824 \
  --max-model-len 8192 \
  --max-num-seqs 8 \
  --max-num-batched-tokens 2048 \
  --max-cudagraph-capture-size 16 \
  --kv-cache-dtype fp8 \
  --mamba-ssm-cache-dtype float16 \
  --enable-prefix-caching \
  --enable-chunked-prefill
```

*(If you want slightly lower TTFT and can spare `+436 MB` VRAM, swap `--attention-backend TRITON_ATTN` for `--attention-backend FLASHINFER` with `CUDA_HOME` configured.)*

---

## Run on Google Colab (L4 24 GB) with an AI Agent

[`AGENT.md`](AGENT.md) is a complete runbook for an autonomous agent running inside Colab: clone, install vLLM, benchmark **Qwen3.5-4B** and **Qwen3.5-9B** with concurrency 2/4/8/16/32 and longer contexts (1k/8k/16k inputs), run a single-variable optimization loop, generate plots/report, and push results. The runner is [`benchmarks/run_colab_l4.py`](benchmarks/run_colab_l4.py) (`--concurrency 2 4 8 16 32 --input-len N --max-model-len N`).

## Self-Contained Setup & Reproduction Guide

Everything (Python `3.12`, `.venv/`, `uv` cache, HuggingFace models, Triton/Torch/FlashInfer/Matplotlib caches, logs, and results) is kept inside this repository directory.

### Prerequisites
- Linux or WSL2 with an NVIDIA GPU (8 GB+ VRAM) and CUDA driver installed
- [`uv`](https://docs.astral.sh/uv/) (`>= 0.10`)

### 1. Clone & Pin Local Caches
```bash
git clone https://github.com/shahedmomenzadeh/qwen35-4B-local-bench.git
cd qwen35-4B-local-bench
mkdir -p .cache/uv .cache/uv-python .cache/huggingface .cache/vllm .cache/vllm-config .cache/torch/inductor .cache/triton .cache/flashinfer .cache/xdg .cache/matplotlib
source env.sh
```

### 2. Install Python 3.12 & Dependencies with `uv`
```bash
uv sync --python 3.12
```

### 3. Pre-Download Models into `.cache/huggingface`
```bash
source env.sh
.venv/bin/python -c "
from huggingface_hub import snapshot_download
snapshot_download('QuantTrio/Qwen3.5-4B-AWQ')
snapshot_download('Qwen/Qwen3.5-4B')
"
```

### 4. Run the Benchmark Suite
Run all 6 phases sequentially (or pass `--phases <phase_name>` for a subset):
```bash
.venv/bin/python benchmarks/run_benchmarks.py
```

### 5. Generate Plots & Markdown Report
```bash
.venv/bin/python benchmarks/plot_results.py
.venv/bin/python benchmarks/parse_results.py
```
Outputs are written to `benchmarks/plots/*.png` and [`benchmarks/BENCHMARK_REPORT.md`](benchmarks/BENCHMARK_REPORT.md).

---

## Repository Structure

```text
.
├── env.sh                         # Self-contained cache & path environment variables
├── pyproject.toml                 # uv project definition (Python 3.12, vllm, matplotlib)
├── uv.lock                        # Locked dependency graph
├── README.md
└── benchmarks/
    ├── BENCHMARK_REPORT.md        # Full generated Markdown report
    ├── system_info.txt            # GPU, driver, PyTorch, vLLM, and RAM info
    ├── run_benchmarks.py          # Autonomous 6-phase runner with VRAM polling & fallbacks
    ├── parse_results.py           # Result & log parser generating BENCHMARK_REPORT.md
    ├── plot_results.py            # High-DPI comparison plot generator
    ├── plots/                     # Generated PNG charts
    ├── results/                   # Per-phase vllm bench JSON & metadata files
    └── logs/                      # Full vllm serve & bench logs for every phase
```
