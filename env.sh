#!/usr/bin/env bash
# Self-contained environment variables keeping all caches and downloads inside the workspace.
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export UV_CACHE_DIR="${PROJECT_ROOT}/.cache/uv"
export UV_PYTHON_INSTALL_DIR="${PROJECT_ROOT}/.cache/uv-python"
export UV_LINK_MODE="copy"
export HF_HOME="${PROJECT_ROOT}/.cache/huggingface"
export VLLM_CACHE_ROOT="${PROJECT_ROOT}/.cache/vllm"
export TORCH_HOME="${PROJECT_ROOT}/.cache/torch"
export TORCHINDUCTOR_CACHE_DIR="${PROJECT_ROOT}/.cache/torch/inductor"
export TRITON_CACHE_DIR="${PROJECT_ROOT}/.cache/triton"
export FLASHINFER_WORKSPACE_BASE="${PROJECT_ROOT}/.cache/flashinfer"
export XDG_CACHE_HOME="${PROJECT_ROOT}/.cache/xdg"
export VLLM_NO_USAGE_STATS="1"
export VLLM_CONFIG_ROOT="${PROJECT_ROOT}/.cache/vllm-config"
export MPLCONFIGDIR="${PROJECT_ROOT}/.cache/matplotlib"
export VLLM_USE_FLASHINFER_SAMPLER="0"
export PATH="${PROJECT_ROOT}/.venv/bin:${PATH}"
