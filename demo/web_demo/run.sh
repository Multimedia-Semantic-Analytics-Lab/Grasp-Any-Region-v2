#!/usr/bin/env bash
set -euo pipefail
DEMO_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd -- "$DEMO_DIR/../.." && pwd)
if [[ -z "${DEMO_PYTHON:-}" ]]; then
  if [[ -x "$PROJECT_ROOT/.venv/bin/python" ]]; then
    DEMO_PYTHON="$PROJECT_ROOT/.venv/bin/python"
  else
    DEMO_PYTHON=python3
  fi
fi
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
exec "$DEMO_PYTHON" "$DEMO_DIR/app.py" "$@"
