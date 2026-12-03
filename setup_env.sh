#!/usr/bin/env bash
# Install the main environment; [all] adds vLLM in the SAME environment.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROFILE=main
case "${1:-}" in
    all|'[all]') PROFILE=all; shift ;;
    main) shift ;;
    -h|--help)
        cat <<'HELP'
Usage: bash setup_env.sh [all] [uv sync options]
  bash setup_env.sh          Main environment: HF inference, SFT, evaluation, web demo
  bash setup_env.sh '[all]'  Main environment + vLLM and GAR plugin
  bash setup_env.sh all      Alias for [all]

Both modes use <repository>/.venv, or GAR_VENV if explicitly set.
Python 3.12 and the root uv.lock select the CUDA 12.9 wheel stack.
Already installed optional packages are retained (uv sync --inexact).
OPD is maintained separately and is not included in [all].
Additional options such as --dry-run, --offline, or --group dev go to uv sync.
HELP
        exit 0 ;;
    ''|--*) ;;
    *) echo "Unknown install profile: $1. Use no profile or '[all]'." >&2; exit 2 ;;
esac
if ! command -v uv >/dev/null 2>&1; then
    echo "uv is required: https://docs.astral.sh/uv/" >&2
    exit 1
fi
GAR_VENV=$(realpath -m -- "${GAR_VENV:-${HERE}/.venv}")
export UV_PROJECT_ENVIRONMENT="${GAR_VENV}"
EXTRAS=(--extra sft --extra eval)
if [[ "${PROFILE}" == all ]]; then
    EXTRAS=(--extra all)
fi
printf 'Installing %s into %s\n' "${PROFILE}" "${GAR_VENV}"
uv sync --project "${HERE}" --python 3.12 --locked --inexact "${EXTRAS[@]}" "$@"
# A dry run must not import packages or require an environment to exist.
for arg in "$@"; do
    if [[ "${arg}" == --dry-run ]]; then exit 0; fi
done
"${GAR_VENV}/bin/python" - "${HERE}" "${PROFILE}" <<'PY'
from importlib import metadata
from pathlib import Path
import sys
assert sys.version_info[:2] == (3, 12)
for name in ('grasp-any-region', 'torch', 'transformers', 'ms-swift', 'pandas'):
    print(f'{name}=={metadata.version(name)}')
if sys.argv[2] == 'all':
    import vllm_gar_qwen35
    expected = Path(sys.argv[1]) / 'inference/vllm/vllm_gar_qwen35'
    assert Path(vllm_gar_qwen35.__file__).resolve().parent == expected.resolve(), vllm_gar_qwen35.__file__
    assert any(p.name == 'register_gar_qwen35' and p.value == 'vllm_gar_qwen35:register'
               for p in metadata.entry_points(group='vllm.general_plugins'))
    print(f'vllm=={metadata.version("vllm")}')
    print(f'GAR plugin: {vllm_gar_qwen35.__file__}')
PY
printf '\nActivate: source %q/bin/activate\n' "${GAR_VENV}"
