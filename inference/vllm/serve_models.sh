#!/usr/bin/env bash
# Select GAR-v2 or GAR-Lite and launch the shared vLLM runtime.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
MODE=${1:-gar-lite}
case "${MODE}" in
  gar-v2) MODEL_PATH=${2:-laolida-w/GAR-v2-4B}; export GAR_MAX_IMAGES=${GAR_MAX_IMAGES:-1} ;;
  gar-lite) MODEL_PATH=${2:-laolida-w/GAR-Lite-4B}; export GAR_MAX_IMAGES=${GAR_MAX_IMAGES:-2} ;;
  -h|--help) echo 'Usage: bash inference/vllm/serve_models.sh gar-v2|gar-lite [model] [vllm serve options]'; exit 0 ;;
  *) echo "Unknown model kind: ${MODE}" >&2; exit 2 ;;
esac
export GAR_PORT=${GAR_PORT:-${PORT:-8000}}
export API_SERVER_COUNT=${API_SERVER_COUNT:-1}
export MAX_MODEL_LEN=${MAX_MODEL_LEN:-16384}
# Preserve vLLM's previous API model ID unless explicitly overridden.
export GAR_MODEL_NAME=${GAR_MODEL_NAME:-${MODEL_PATH}}
exec bash "${HERE}/serve.sh" "${MODEL_PATH}" "${@:3}"
