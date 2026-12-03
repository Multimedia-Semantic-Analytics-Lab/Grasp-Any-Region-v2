# Supervised Fine-Tuning (`train/sft/`)

Both **GAR-v2** (mask-grounded expert) and **GAR-Lite Stage-1 Cold-Start SFT** use `ms-swift` with the repository's external plugins (`train/sft/gar_v2/plugin.py` and `train/sft/gar_lite/plugin.py`). Run all commands from the repository root after activating the main environment (`bash setup_env.sh`).

## 1. GAR-v2 (Mask + RoI Feature Replay)

Configure dataset paths and base model in [configs/gar_v2.yaml](configs/gar_v2.yaml), then launch:

```bash
bash train/sft/train_gar_v2.sh train/sft/configs/gar_v2.yaml 8
```

After training, export an `ms-swift` checkpoint into the HuggingFace / vLLM directory format (adds `GAR_Qwen35` config, `configuration_gar_qwen35.py`, tokenizer, and processor settings):

```bash
python train/sft/gar_v2/export_hf.py checkpoints/gar_v2_4b/checkpoint-7822 \
  --base-model Qwen/Qwen3.5-4B \
  --output outputs/hf/GAR-v2-4B \
  --copy-weights
```

Weights are copied by default, including all indexed shards. Use `--symlink-weights`
only for local serving when the original checkpoint will remain available.
The exporter bundles the runtime and preprocessing templates from `model_code/`;
these are export inputs, not inference-time repository dependencies.
See [model package contents](MODEL_PACKAGE.md) for the required exported files.

## 2. GAR-Lite Stage-1 Cold-Start SFT

Configure `QWEN35_LITE_DATA` and input mode in [configs/gar_lite.yaml](configs/gar_lite.yaml):

- `QWEN35_LITE_INPUT_MODE`: `bbox` | `crop` | `bbox_crop` | `mixed` (default `mixed` for Crop50)
- `QWEN35_LITE_DATA_FORMAT`: `prepared` (teacher cold-start JSONL) or `raw` (GAR JSON shards)
- `QWEN35_LITE_CAPTION_CROP_PROBABILITY`: `0.5` (Crop50 protocol; whole-image rows stay unchanged)
- `QWEN35_LITE_REGION_CROP_PROBABILITY`: `0.0` (multi-region VQA/relation stays bbox-only)

Launch Stage-1 cold-start SFT:

```bash
bash train/sft/train_gar_lite.sh train/sft/configs/gar_lite.yaml 8
```

## 3. Data Preparation Utilities (`train/sft/data/`)

- `apply_audit_indices.py`: Filter upstream DAM-1.5M / Fine-Grained-456K JSONs with audited keep-indices (see [datasets.md](../../datasets.md)).
- `prepare_teacher_coldstart.py`: Build reproducible teacher cold-start SFT mixes with cropped views.
- `prepare_crop50_sft.py`: Prepare per-region crop candidates for `mixed` (Crop50) SFT runs.
