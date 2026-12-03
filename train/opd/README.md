# OPD Quick Start

## Environment

OPD retains a separate pinned environment. Run this setup once from the repository root; choose a persistent `VERL_ROOT` for long-running work:

```bash
export UV_PROJECT_ENVIRONMENT="$PWD/train/opd/envs/opd_vllm/.venv"
export VERL_ROOT=/tmp/gar-verl
uv sync --locked --project train/opd/envs/opd_vllm
git clone https://github.com/verl-project/verl "$VERL_ROOT"
git -C "$VERL_ROOT" checkout --detach c791da0bfcd7d7b560b1e461d2c188145b39c353
"$UV_PROJECT_ENVIRONMENT/bin/python" -m train.opd.prepare_verl "$VERL_ROOT"
uv pip install --python "$UV_PROJECT_ENVIRONMENT/bin/python" --no-deps -e "$VERL_ROOT"
export PYTHONPATH="$VERL_ROOT:$PWD:${PYTHONPATH:-}"
```

## Prepare and train

For custom pools, follow the [OPD data contract](docs/data.md) and prepare them with:

```bash
"$UV_PROJECT_ENVIRONMENT/bin/python" -m train.opd.data.prepare \
  --region /datasets/prepared-region60k.parquet \
  --general /datasets/prepared-general30k.parquet --output /datasets/mopd90k
```

Set HF-ready models and prepared data, then launch. The default [mopd.yaml](configs/mopd.yaml) uses eight GPUs:

```bash
export STUDENT_MODEL=/models/GAR-Lite-4B
export REGION_TEACHER=/models/GAR-v2-4B-HF
export GENERAL_TEACHER=/models/Qwen3.5-4B
export TRAIN_FILE=/datasets/mopd90k/train.parquet
export VAL_FILE=/datasets/mopd90k/smoke.parquet
"$UV_PROJECT_ENVIRONMENT/bin/python" -m train.opd.preflight --length-check-samples -1
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  bash train/opd/train.sh --run-dir outputs/opd/gar-lite-4b
```

## Resume and export

Add `--dry-run` to inspect the launch, `--config /path/to/mopd.yaml` to change the recipe, or `--resume latest` to resume explicitly. Export with:

```bash
"$UV_PROJECT_ENVIRONMENT/bin/python" -m train.opd.export \
  --checkpoint-root outputs/opd/gar-lite-4b/checkpoints \
  --base-model /models/Qwen3.5-4B --output outputs/hf/GAR-Lite-4B
```
