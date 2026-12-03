#!/usr/bin/env bash
# SFT uses the main environment; MoPD uses the separate pinned OPD environment.
# STAGE=opd (default): arguments are forwarded to python -m train.opd.train.
# STAGE=coldstart: arguments retain the original SFT config / GPU-count contract.
set -euo pipefail
REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export UV_CACHE_DIR=${UV_CACHE_DIR:-/tmp/uv-gar-opd}
cd "${REPO_ROOT}"
case "${STAGE:-opd}" in
  coldstart)
    exec bash "${REPO_ROOT}/train/sft/train_gar_lite.sh" "$@"
    ;;
  opd)
    export UV_PROJECT_ENVIRONMENT=${UV_PROJECT_ENVIRONMENT:-/tmp/gar-opd-vllm}
    exec uv run --frozen --project train/opd/envs/opd_vllm python -m train.opd.train "$@"
    ;;
  *)
    echo 'Use STAGE=opd or STAGE=coldstart. Pass the resulting SFT checkpoint explicitly as STUDENT_MODEL.' >&2
    exit 2
    ;;
esac
