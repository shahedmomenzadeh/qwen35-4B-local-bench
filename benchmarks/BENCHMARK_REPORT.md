# vLLM Benchmark Report: Qwen3.5-4B on RTX 4060 8GB (WSL2)

## 1. Hardware & Architecture Redesign Summary

All 6 phases were executed in text-only mode (`--language-model-only`) using `vllm 0.34.0` on an RTX 4060 Laptop GPU (8188 MiB total VRAM, SM89 Ada Lovelace) with 7.6 GiB WSL2 RAM, calibrated around five observed hardware/engine constraints:

1. **Windows WDDM Host VRAM Overhead:** Only `6.88 GiB / 8.00 GiB` VRAM is free at startup inside WSL2 (`1.12 GiB` held by the Windows desktop/display).
2. **`ExtensibleKVCache` Sizing in vLLM 0.34.0:** Default `ExtensibleKVCache` enforces `KV_CACHE_MARGIN_FLOOR_BYTES = 1.00 GiB` on top of `0.79 GiB` of PyTorch reservation growth, leaving only `0.09 GiB` out of `1.90 GiB` post-weight VRAM on an 8 GB card. Passing `--no-enable-extensible-kv-cache --gpu-memory-utilization 0.80 --kv-cache-memory-bytes 1073741824` (or `858993459` / `0.80 GiB` for Phase 3 MTP) satisfies `request_memory()` (`6.40 GiB <= 6.88 GiB`) and allocates a deterministic `1.00 GiB` KV/Mamba cache with `~0.90 GiB` left for activations and capped CUDA graphs.
3. **Qwen3.5-4B Hybrid VLM + Partial AWQ Footprint:** `--language-model-only` drops the 24-layer vision encoder and 16k multimodal encoder cache (`~1.8 GiB` saved, leaving `4.93 GiB` text weights). Combining `--kv-cache-dtype fp8` with `--mamba-ssm-cache-dtype float16` cuts the 24-layer GatedDeltaNet + 8-layer GQA hybrid cache footprint roughly in half.
4. **Concurrency & CUDA Graph Sizing:** Default `max_num_seqs=256` exceeded available hybrid Mamba blocks (`81`), and default `max_cudagraph_capture_size=512` wasted memory/warmup. Capping `--max-num-seqs 4`/`8` and `--max-cudagraph-capture-size 8`/`16` aligns with laptop concurrency (`2`).
5. **vLLM 0.34 Attention/Offload & FlashInfer Toolchain:** Explicit `--attention-backend` (`FLASH_ATTN`, `TRITON_ATTN`, `FLASHINFER`) replaces the removed `VLLM_ATTENTION_BACKEND` env var; Phase 4 uses `--kv-offloading-size 2` (`SupportsHMA` native `OffloadingConnector`) suited to 7.6 GiB WSL2 RAM; Phase 5B uses a local `.cache/cuda-home` shim with `FLASHINFER_EXTRA_CUDAFLAGS` for `nvcc 13.5` + `g++ 15.2`.

## 2. Summary Comparison

| Phase | Status | Peak VRAM (MB) | Output Throughput (tok/s) | Mean TTFT (ms) | P99 TTFT (ms) | Mean ITL (ms) | Mean TPOT (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Phase 1: Naive Baseline (INT4 AWQ + Eager + FlashAttn) | SUCCESS | 6402 | 70.73 | 557.05 | 1362.60 | 26.20 | 26.20 |
| Phase 2: FP8 KV + FP16 SSM + Prefix + Chunked (Triton) | SUCCESS | 6416 | 63.43 | 835.26 | 3227.45 | 28.38 | 28.38 |
| Phase 3: Native FP8 + MTP Speculative Decoding (Triton) | SUCCESS | 6262 | 59.04 | 423.09 | 1274.63 | 36.05 | 31.19 |
| Phase 4: Native CPU KV Cache Offloading (2 GiB) | SUCCESS | 6554 | 78.82 | 676.17 | 939.10 | 22.82 | 22.82 |
| Phase 5A: AWQ Marlin + CUDA Graphs (Triton) | SUCCESS | 6554 | 79.43 | 597.35 | 845.58 | 22.93 | 22.93 |
| Phase 5B: AWQ Marlin + CUDA Graphs (FlashInfer) | SUCCESS | 6990 | 79.31 | 589.38 | 823.00 | 23.00 | 23.00 |

## 3. Speedup / Change Relative to Phase 1 (Naive Baseline)

| Phase | Output Throughput vs P1 | Mean TTFT vs P1 | P99 TTFT vs P1 | Mean ITL vs P1 | Mean TPOT vs P1 |
| --- | --- | --- | --- | --- | --- |
| Phase 1: Naive Baseline (INT4 AWQ + Eager + FlashAttn) | Baseline | Baseline | Baseline | Baseline | Baseline |
| Phase 2: FP8 KV + FP16 SSM + Prefix + Chunked (Triton) | -10.3% (slower) | +49.9% (slower) | +136.9% (slower) | +8.3% (slower) | +8.3% (slower) |
| Phase 3: Native FP8 + MTP Speculative Decoding (Triton) | -16.5% (slower) | -24.0% (faster) | -6.5% (faster) | +37.6% (slower) | +19.0% (slower) |
| Phase 4: Native CPU KV Cache Offloading (2 GiB) | +11.4% (faster) | +21.4% (slower) | -31.1% (faster) | -12.9% (faster) | -12.9% (faster) |
| Phase 5A: AWQ Marlin + CUDA Graphs (Triton) | +12.3% (faster) | +7.2% (slower) | -37.9% (faster) | -12.5% (faster) | -12.5% (faster) |
| Phase 5B: AWQ Marlin + CUDA Graphs (FlashInfer) | +12.1% (faster) | +5.8% (slower) | -39.6% (faster) | -12.2% (faster) | -12.2% (faster) |

## 4. Visual Comparison Plots

### Throughput & Peak VRAM Comparison
![Throughput & Peak VRAM Comparison](plots/throughput_and_vram.png)

### TTFT, TPOT & ITL Latency Comparison
![TTFT, TPOT & ITL Latency Comparison](plots/ttft_tpot_itl_latency.png)

### Relative Speedup vs Phase 1 Naive Baseline
![Relative Speedup vs Phase 1 Naive Baseline](plots/relative_speedup_vs_phase1.png)

### Per-Request End-to-End Latency Distribution
![Per-Request End-to-End Latency Distribution](plots/request_latency_distribution.png)

## 5. Comparative Performance Analysis

- **Eager Baseline vs FP8 KV + Triton (`Phase 1` vs `Phase 2`):** Phase 1 (`FLASH_ATTN` + FP16 KV + FP32 Mamba, eager) achieved `70.73 tok/s` at `6402 MB` peak VRAM (`max_model_len=4096`). Phase 2 doubled context length to `8192` and concurrency to `8` within virtually identical VRAM (`6416 MB`) using `--kv-cache-dtype fp8` and `--mamba-ssm-cache-dtype float16`, though eager `TRITON_ATTN` lowered throughput to `63.43 tok/s` (showing that FP8 KV capacity gains need CUDA graphs to recover kernel-launch latency).
- **Native Ada FP8 + MTP Speculative Decoding (`Phase 3`):** Online FP8 quantization of all 250 linear layers on `Qwen/Qwen3.5-4B` produced the **lowest peak VRAM** (`6262 MB`) and **fastest Mean TTFT** (`423.09 ms`). However, on synthetic `--dataset-name random` tokens (incompressible entropy), MTP acceptance rate is inherently low (~7.9%, ~1.16 tokens/step), so MTP draft overhead yielded `59.04 tok/s` vs `79.43 tok/s` without speculation.
- **Native CPU KV Cache Offloading (`Phase 4`):** With a `2 GiB` CPU offload buffer on 7.6 GiB WSL2 RAM, Phase 4 achieved `78.82 tok/s` at `6554 MB` peak VRAM (Mean TTFT `676.17 ms`, Mean TPOT `22.82 ms`), demonstrating the throughput/latency trade-off of host-RAM KV swapping on WSL2 pageable memory.
- **CUDA Graphs + AWQ Marlin (`Phase 5A` vs `Phase 5B`):** Enabling CUDA graphs (`max_cudagraph_capture_size=16`) with AWQ Marlin jumped throughput to **`79.43 tok/s`** (`TRITON_ATTN`, `6554 MB` VRAM) and **`79.31 tok/s`** (`FLASHINFER`, `6990 MB` VRAM), collapsing per-request TPOT variance (`std ~0.25 ms`). `FLASHINFER` nudged Mean/P99 TTFT slightly lower (`589.38 ms` / `823.00 ms` vs `597.35 ms` / `845.58 ms`) at the cost of `+436 MB` workspace VRAM (`6990 MB` / `7045 MB` free).

## 6. Errors, Retries, and Notable Warnings

### Phase 1: Naive Baseline (INT4 AWQ + Eager + FlashAttn)
- **Status:** `SUCCESS` (OK)
- **Notable Log Warnings:**
  - `[phase1_naive_baseline.log] (APIServer pid=23) WARNING 11-30 16:05:33 [vllm.py:1709] Enforce eager set, disabling torch.compile, CUDAGraphs, and JIT kernel warmup. This is equivalent to setting -cc.mode=none -cc.cudagraph_mode=none and --kernel_con`
  - `[phase1_naive_baseline.log] (EngineCore pid=70) WARNING 11-30 16:08:04 [buffer_utils.py:69] Pinned host memory is not available on this platform; UVA buffers fall back to pageable host memory with explicit host-to-device copies.`
  - `[phase1_naive_baseline.log] (EngineCore pid=70) WARNING 11-30 16:09:01 [vllm.py:1709] Enforce eager set, disabling torch.compile, CUDAGraphs, and JIT kernel warmup. This is equivalent to setting -cc.mode=none -cc.cudagraph_mode=none and --kernel_co`
  - `[phase1_naive_baseline.log] (APIServer pid=23) WARNING 11-30 16:09:10 [model.py:1931] Default vLLM sampling parameters have been overridden by the model's `generation_config.json`: `{'repetition_penalty': 1.0, 'presence_penalty': 1.5, 'temperature'`
  - `[phase1_naive_baseline.log] (APIServer pid=23) WARNING 11-30 16:09:11 [serving.py:320] The chat template requires system-first ordering, so inline system messages in /v1/messages requests (e.g. Claude Code's per-turn reminders) are merged into the `
  - `[phase1_naive_baseline_bench.log] WARNING: vllm bench serve no longer sets temperature==0 (greedy) in requests by default. The default will be determined on the server side and can be model/API specific. For the old behavior, include --temperature=0.`

### Phase 2: FP8 KV + FP16 SSM + Prefix + Chunked (Triton)
- **Status:** `SUCCESS` (OK)
- **Notable Log Warnings:**
  - `[phase2_kv_fp8_prefix_chunked.log] (APIServer pid=693) WARNING 11-30 16:16:41 [config.py:1311] Qwen3.5 model specifies mamba_ssm_dtype='float32' in its config, but --mamba-ssm-cache-dtype='float16' was passed. Using the user-specified value.`
  - `[phase2_kv_fp8_prefix_chunked.log] (APIServer pid=693) WARNING 11-30 16:16:42 [vllm.py:1709] Enforce eager set, disabling torch.compile, CUDAGraphs, and JIT kernel warmup. This is equivalent to setting -cc.mode=none -cc.cudagraph_mode=none and --kernel_co`
  - `[phase2_kv_fp8_prefix_chunked.log] (EngineCore pid=738) WARNING 11-30 16:19:27 [buffer_utils.py:69] Pinned host memory is not available on this platform; UVA buffers fall back to pageable host memory with explicit host-to-device copies.`
  - `[phase2_kv_fp8_prefix_chunked.log] (EngineCore pid=738) WARNING 11-30 16:20:47 [vllm.py:1709] Enforce eager set, disabling torch.compile, CUDAGraphs, and JIT kernel warmup. This is equivalent to setting -cc.mode=none -cc.cudagraph_mode=none and --kernel_c`
  - `[phase2_kv_fp8_prefix_chunked.log] (APIServer pid=693) WARNING 11-30 16:20:52 [model.py:1931] Default vLLM sampling parameters have been overridden by the model's `generation_config.json`: `{'repetition_penalty': 1.0, 'presence_penalty': 1.5, 'temperature`
  - `[phase2_kv_fp8_prefix_chunked.log] (APIServer pid=693) WARNING 11-30 16:20:52 [serving.py:320] The chat template requires system-first ordering, so inline system messages in /v1/messages requests (e.g. Claude Code's per-turn reminders) are merged into the`
  - `[phase2_kv_fp8_prefix_chunked_bench.log] WARNING: vllm bench serve no longer sets temperature==0 (greedy) in requests by default. The default will be determined on the server side and can be model/API specific. For the old behavior, include --temperature=0.`

### Phase 3: Native FP8 + MTP Speculative Decoding (Triton)
- **Status:** `SUCCESS` (OK)
- **Notable Log Warnings:**
  - `[phase3_fp8_mtp_spec.log] (APIServer pid=1408) WARNING 11-30 16:28:17 [config.py:94] Enabling num_speculative_tokens > 1 will run multiple times of forward on same MTP layer,which may result in lower acceptance rate`
  - `[phase3_fp8_mtp_spec.log] (APIServer pid=1408) WARNING 11-30 16:28:17 [config.py:1311] Qwen3.5 model specifies mamba_ssm_dtype='float32' in its config, but --mamba-ssm-cache-dtype='float16' was passed. Using the user-specified value.`
  - `[phase3_fp8_mtp_spec.log] (APIServer pid=1408) WARNING 11-30 16:28:21 [weight_utils.py:383] --quantization fp8 is deprecated for online quantization; use --quantization fp8_per_tensor instead.`
  - `[phase3_fp8_mtp_spec.log] (APIServer pid=1408) WARNING 11-30 16:28:21 [vllm.py:2282] max_num_scheduled_tokens is set to 2048 based on the speculative decoding settings. This may lead to suboptimal performance. Consider increasing max_num_batched_`
  - `[phase3_fp8_mtp_spec.log] (APIServer pid=1408) WARNING 11-30 16:28:21 [vllm.py:2588] cudagraph_capture_sizes and max_cudagraph_capture_size are deprecated. Set the token counts of prefill CUDA graphs with prefill_cudagraph_capture_token_sizes or `
  - `[phase3_fp8_mtp_spec.log] (EngineCore pid=1453) WARNING 11-30 16:31:05 [buffer_utils.py:69] Pinned host memory is not available on this platform; UVA buffers fall back to pageable host memory with explicit host-to-device copies.`
  - `[phase3_fp8_mtp_spec.log] (EngineCore pid=1453) WARNING 11-30 16:32:53 [kv_cache_planning.py:583] Add 3 padding layers, may waste at most 12.50% KV cache memory`
  - `[phase3_fp8_mtp_spec.log] (EngineCore pid=1453) WARNING 11-30 16:34:36 [vllm.py:2282] max_num_scheduled_tokens is set to 2048 based on the speculative decoding settings. This may lead to suboptimal performance. Consider increasing max_num_batched`
  - `[phase3_fp8_mtp_spec.log] (APIServer pid=1408) WARNING 11-30 16:34:42 [serving.py:320] The chat template requires system-first ordering, so inline system messages in /v1/messages requests (e.g. Claude Code's per-turn reminders) are merged into th`
  - `[phase3_fp8_mtp_spec.log] (EngineCore pid=1453) WARNING 11-30 16:37:26 [jit_monitor.py:143] Triton kernel JIT compilation during inference: kernel_unified_attention. This causes a latency spike; consider extending warmup to cover this shape/confi`

### Phase 4: Native CPU KV Cache Offloading (2 GiB)
- **Status:** `SUCCESS` (OK)
- **Notable Log Warnings:**
  - `[phase4_cpu_kv_offload.log] (APIServer pid=24) WARNING 11-30 17:13:09 [config.py:1311] Qwen3.5 model specifies mamba_ssm_dtype='float32' in its config, but --mamba-ssm-cache-dtype='float16' was passed. Using the user-specified value.`
  - `[phase4_cpu_kv_offload.log] (APIServer pid=24) WARNING 11-30 17:13:09 [vllm.py:2588] cudagraph_capture_sizes and max_cudagraph_capture_size are deprecated. Set the token counts of prefill CUDA graphs with prefill_cudagraph_capture_token_sizes or ma`
  - `[phase4_cpu_kv_offload.log] (EngineCore pid=71) WARNING 11-30 17:15:22 [buffer_utils.py:69] Pinned host memory is not available on this platform; UVA buffers fall back to pageable host memory with explicit host-to-device copies.`
  - `[phase4_cpu_kv_offload.log] (EngineCore pid=71) WARNING 11-30 17:16:12 [base.py:238] Initializing KVConnectorBase_V1. This API is experimental and subject to change in the future as we iterate the design.`
  - `[phase4_cpu_kv_offload.log] (EngineCore pid=71) WARNING 11-30 17:16:36 [base.py:238] Initializing KVConnectorBase_V1. This API is experimental and subject to change in the future as we iterate the design.`
  - `[phase4_cpu_kv_offload.log] (APIServer pid=24) WARNING 11-30 17:16:42 [model.py:1931] Default vLLM sampling parameters have been overridden by the model's `generation_config.json`: `{'repetition_penalty': 1.0, 'presence_penalty': 1.5, 'temperature'`
  - `[phase4_cpu_kv_offload.log] (APIServer pid=24) WARNING 11-30 17:16:42 [serving.py:320] The chat template requires system-first ordering, so inline system messages in /v1/messages requests (e.g. Claude Code's per-turn reminders) are merged into the `
  - `[phase4_cpu_kv_offload.log] (EngineCore pid=71) WARNING 11-30 17:19:05 [jit_monitor.py:143] Triton kernel JIT compilation during inference: kernel_unified_attention. This causes a latency spike; consider extending warmup to cover this shape/config.`
  - `[phase4_cpu_kv_offload_bench.log] WARNING: vllm bench serve no longer sets temperature==0 (greedy) in requests by default. The default will be determined on the server side and can be model/API specific. For the old behavior, include --temperature=0.`

### Phase 5A: AWQ Marlin + CUDA Graphs (Triton)
- **Status:** `SUCCESS` (OK)
- **Notable Log Warnings:**
  - `[phase5a_awq_marlin_compile.log] (APIServer pid=2165) WARNING 11-30 16:42:29 [config.py:1311] Qwen3.5 model specifies mamba_ssm_dtype='float32' in its config, but --mamba-ssm-cache-dtype='float16' was passed. Using the user-specified value.`
  - `[phase5a_awq_marlin_compile.log] (APIServer pid=2165) WARNING 11-30 16:42:29 [vllm.py:2588] cudagraph_capture_sizes and max_cudagraph_capture_size are deprecated. Set the token counts of prefill CUDA graphs with prefill_cudagraph_capture_token_sizes or `
  - `[phase5a_awq_marlin_compile.log] (EngineCore pid=2210) WARNING 11-30 16:44:48 [buffer_utils.py:69] Pinned host memory is not available on this platform; UVA buffers fall back to pageable host memory with explicit host-to-device copies.`
  - `[phase5a_awq_marlin_compile.log] (APIServer pid=2165) WARNING 11-30 16:46:08 [model.py:1931] Default vLLM sampling parameters have been overridden by the model's `generation_config.json`: `{'repetition_penalty': 1.0, 'presence_penalty': 1.5, 'temperatur`
  - `[phase5a_awq_marlin_compile.log] (APIServer pid=2165) WARNING 11-30 16:46:08 [serving.py:320] The chat template requires system-first ordering, so inline system messages in /v1/messages requests (e.g. Claude Code's per-turn reminders) are merged into th`
  - `[phase5a_awq_marlin_compile.log] (EngineCore pid=2210) WARNING 11-30 16:49:10 [jit_monitor.py:143] Triton kernel JIT compilation during inference: kernel_unified_attention. This causes a latency spike; consider extending warmup to cover this shape/confi`
  - `[phase5a_awq_marlin_compile_bench.log] WARNING: vllm bench serve no longer sets temperature==0 (greedy) in requests by default. The default will be determined on the server side and can be model/API specific. For the old behavior, include --temperature=0.`

### Phase 5B: AWQ Marlin + CUDA Graphs (FlashInfer)
- **Status:** `SUCCESS` (OK)
- **Notable Log Warnings:**
  - `[phase5b_flashinfer.log] (APIServer pid=2840) WARNING 11-30 16:53:19 [config.py:1311] Qwen3.5 model specifies mamba_ssm_dtype='float32' in its config, but --mamba-ssm-cache-dtype='float16' was passed. Using the user-specified value.`
  - `[phase5b_flashinfer.log] (APIServer pid=2840) WARNING 11-30 16:53:19 [vllm.py:2588] cudagraph_capture_sizes and max_cudagraph_capture_size are deprecated. Set the token counts of prefill CUDA graphs with prefill_cudagraph_capture_token_sizes or `
  - `[phase5b_flashinfer.log] (EngineCore pid=2886) WARNING 11-30 16:55:39 [buffer_utils.py:69] Pinned host memory is not available on this platform; UVA buffers fall back to pageable host memory with explicit host-to-device copies.`
  - `[phase5b_flashinfer.log] (EngineCore pid=2886) WARNING 11-30 16:55:56 [flashinfer.py:711] Failed to connect to NVIDIA artifactory: HTTPSConnectionPool(host='edge.urm.nvidia.com', port=443): Max retries exceeded with url: /artifactory/sw-kernelin`
  - `[phase5b_flashinfer.log] (APIServer pid=2840) WARNING 11-30 17:06:21 [model.py:1931] Default vLLM sampling parameters have been overridden by the model's `generation_config.json`: `{'repetition_penalty': 1.0, 'presence_penalty': 1.5, 'temperatur`
  - `[phase5b_flashinfer.log] (APIServer pid=2840) WARNING 11-30 17:06:21 [serving.py:320] The chat template requires system-first ordering, so inline system messages in /v1/messages requests (e.g. Claude Code's per-turn reminders) are merged into th`
  - `[phase5b_flashinfer_bench.log] WARNING: vllm bench serve no longer sets temperature==0 (greedy) in requests by default. The default will be determined on the server side and can be model/API specific. For the old behavior, include --temperature=0.`

## 7. Recommendation for RTX 4060 8GB Laptop

**Winning Configuration:** `Phase 5A: AWQ Marlin + CUDA Graphs (Triton)` (`phase5a_awq_marlin_compile`)

- **Output Throughput:** `79.43 tok/s` (+12.3% (faster) vs Phase 1)
- **Latency:** Mean TTFT `597.35 ms`, Mean ITL `22.93 ms`, Mean TPOT `22.93 ms`
- **Peak VRAM:** `6554 MB` / 8188 MB

**Recommended Launch Command:**
```bash
/mnt/d/programming/vLLM-Benchmark/.venv/bin/vllm serve QuantTrio/Qwen3.5-4B-AWQ --host 127.0.0.1 --port 8000 --language-model-only --quantization awq_marlin --attention-backend TRITON_ATTN --no-enable-extensible-kv-cache --gpu-memory-utilization 0.80 --kv-cache-memory-bytes 1073741824 --max-model-len 8192 --max-num-seqs 8 --max-num-batched-tokens 2048 --max-cudagraph-capture-size 16 --kv-cache-dtype fp8 --mamba-ssm-cache-dtype float16 --enable-prefix-caching --enable-chunked-prefill
```
