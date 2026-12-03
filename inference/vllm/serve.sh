#!/usr/bin/env bash
# Serve a converted GAR model with the standard OpenAI-compatible vLLM API.
# Usage: CUDA_VISIBLE_DEVICES=0 bash serve.sh /path/to/gar-model
#        GAR_PORT=8010 bash serve.sh /path/to/gar-model --enforce-eager
# Environment: GAR_VENV (default repository .venv), GAR_PYTHON, GAR_HOST, GAR_PORT, GAR_MODEL_NAME,
# TP, DP, API_SERVER_COUNT, MAX_MODEL_LEN, MAX_NUM_BATCHED_TOKENS,
# MAX_NUM_SEQS, GPU_MEMORY_UTILIZATION. Remaining arguments go to vllm serve.
# API model name: gar. Send masks using mm_processor_kwargs.gar_regions;
# request_utils.build_chat_request() builds both messages and extra_body.
# GAR feature replay requires one image per request; video, encoder data
# parallelism and cudagraph_mm_encoder are not supported.
set -euo pipefail

if [[ $# -eq 0 || "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    sed -n '2,11p' "${BASH_SOURCE[0]}"
    if [[ $# -eq 0 ]]; then exit 2; else exit 0; fi
fi
MODEL=$1
shift
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
GAR_VENV=${GAR_VENV:-${HERE}/../../.venv}
if [[ -z "${GAR_PYTHON:-}" ]]; then
    if [[ -x "${GAR_VENV}/bin/python" ]]; then
        GAR_PYTHON="${GAR_VENV}/bin/python"
    else
        GAR_PYTHON=python
    fi
fi

"${GAR_PYTHON}" - <<'PY'
from importlib import metadata
plugins = metadata.entry_points(group="vllm.general_plugins")
if not any(p.name == "register_gar_qwen35" and p.value == "vllm_gar_qwen35:register" for p in plugins):
    raise SystemExit("GAR plugin is not installed in this Python environment; run the repository setup_env.sh '[all]' first.")
PY

# If a plugin allowlist was supplied, retain it and include GAR in all workers.
if [[ -n "${VLLM_PLUGINS:-}" ]]; then
    case ",${VLLM_PLUGINS}," in
        *,register_gar_qwen35,*) ;;
        *) export VLLM_PLUGINS="${VLLM_PLUGINS},register_gar_qwen35" ;;
    esac
else
    unset VLLM_PLUGINS
fi
export VLLM_USE_DEEP_GEMM=${VLLM_USE_DEEP_GEMM:-0}
if [[ ",${VLLM_DISABLED_KERNELS:-}," != *,deep_gemm,* ]]; then
    export VLLM_DISABLED_KERNELS="${VLLM_DISABLED_KERNELS:+${VLLM_DISABLED_KERNELS},}deep_gemm"
fi
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM:-false}

# Use this interpreter for the CLI and its workers, not another environment's vllm executable.
exec "${GAR_PYTHON}" -m vllm.entrypoints.cli.main serve "${MODEL}" \
    --host "${GAR_HOST:-0.0.0.0}" \
    --port "${GAR_PORT:-8000}" \
    --served-model-name "${GAR_MODEL_NAME:-gar}" \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size "${TP:-1}" \
    --data-parallel-size "${DP:-1}" \
    --api-server-count "${API_SERVER_COUNT:-4}" \
    --max-model-len "${MAX_MODEL_LEN:-32768}" \
    --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS:-16384}" \
    --max-num-seqs "${MAX_NUM_SEQS:-256}" \
    --limit-mm-per-prompt "{\"image\": ${GAR_MAX_IMAGES:-1}}" \
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.9}" \
    --no-enable-prefix-caching \
    --default-chat-template-kwargs '{"enable_thinking": false}' \
    "$@"
