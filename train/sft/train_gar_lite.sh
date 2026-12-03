#!/usr/bin/env bash
# Launch GAR-Lite cold-start supervised fine-tuning (ms-swift)
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
CONFIG_PATH=${1:-${REPO_ROOT}/train/sft/configs/gar_lite.yaml}
NPROC_PER_NODE=${2:-8}

cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
NPROC_PER_NODE="${NPROC_PER_NODE}" swift sft "${CONFIG_PATH}" "${@:3}"
