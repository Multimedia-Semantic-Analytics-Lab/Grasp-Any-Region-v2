# Evaluation

Use the [main environment](../README.md#installation), with `[all]` for vLLM. Run all commands from the repository root.

## Regional Quick Start

```bash
python evaluation/run_eval.py --benches all \
  --model-kind gar --model-path laolida-w/GAR-v2-4B --backend hf \
  --data-root data/benchmarks --test-data-root test_data --coco-root data/coco \
  --output-dir outputs/eval/gar-v2-4b --gpus 0,1

python evaluation/run_eval.py --benches all \
  --model-kind lite --model-path laolida-w/GAR-Lite-4B --backend hf \
  --region-mode bbox \
  --data-root data/benchmarks --test-data-root test_data --coco-root data/coco \
  --output-dir outputs/eval/gar-lite-4b --gpus 0,1
```

`all` runs the nine regional tasks below. It does not launch judges or general-image benchmarks. Each GPU reuses one model across its assigned tasks.

GAR-v2 `--model-path` accepts a self-contained exported directory or HF repo ID;
HF evaluation imports the model and preprocessing code from that package.
Raw ms-swift checkpoints must first be exported with
`python train/sft/gar_v2/export_hf.py CHECKPOINT --output MODEL_DIR --base-model BASE_MODEL`.
Do not pass `--base-model` to evaluation. The package already includes the base
configuration, tokenizer and processor. GAR-Lite continues to use native Qwen3.5 HF weights.
Resume signatures include all bundled model-code hashes as well as data and weight identity.

| Task | Benchmark | Scoring |
| --- | --- | --- |
| `dlc`, `paradlc` | DLC / ParaDLC descriptions | Text-QA judge |
| `gar_vqa` | GAR multi-region VQA | Answer-letter accuracy |
| `gar_simple`, `gar_detailed` | GAR regional captions | Multimodal caption judge |
| `ferret`, `mdvp` | Regional descriptions | Reference-based judge |
| `lvis`, `paco` | Region classification | Semantic similarity / IoU |

## Data

Download benchmark data separately. The default layout is:

```text
data/benchmarks/
  DLCBench/annotations.json
  ParaDLC-Bench/annotations/annotations.json
  GAR-Bench/annotations/GAR-Bench-VQA.json
  GAR-Bench/annotations/GAR-Bench-Caption-Simple.json
  GAR-Bench/annotations/GAR-Bench-Caption-Detailed.json
  Ferret-Bench/annotations/box_refer_caption.json
  MDVP-Bench/annotations/mdvp_caption_mask.json
test_data/
  MDVP-LVIS/lvis_val_1k_category.json
  MDVP-PACO/paco_val_1k_category.json
data/coco/
  train2017/
  val2017/
```

DLC images go in `DLCBench/images/`; ParaDLC and GAR images in their `annotations/images/`. Ferret expects `annotations/coco/val2017/`; MDVP image paths resolve beneath `MDVP-Bench/`. To use another layout, pass `--data-config region_data.json`:

```json
{
  "dlc": {"anno_file": "/datasets/DLC/annotations.json", "image_folder": "/datasets/DLC"},
  "paco": {"anno_file": "/datasets/paco.json", "image_folder": "/datasets/coco"}
}
```

Relative paths in this JSON resolve against its directory.

## Common options

| Option | Use |
| --- | --- |
| `--benches dlc gar_vqa` | Select tasks; `gar` expands to all three GAR tasks |
| `--limit 2` | Small inference smoke run |
| `--dry-run` | Inspect paths and GPU assignments |
| `--check-data --limit 2` | Check data without loading weights |
| `--backend vllm --batch-size 4 --gpu-memory-utilization 0.8` | Batched vLLM inference; GAR requires exported weights |
| `--region-mode bbox_crop --bbox-crop-prompt original_crop` | Lite original image plus region crops |
| `--max-new-tokens 512 --max-pixels 4456448` | Generation and image budgets |
| `--resume` | Continue the same model/data/protocol run; retry failed samples |

Outputs contain one prediction JSON per task, `*.state.json`, `summary.json`, and `gar_vqa_acc.json`. Use a new output directory when changing models, images or protocols. See `python evaluation/run_eval.py --benches all --help` for all options.

## Judging

Judging is a separate, explicit stage. For DLC, supply the official QA/class files and an OpenAI-compatible LLaMA-3.1-8B endpoint:

```bash
python evaluation/run_eval.py dlc --stage judge \
  --pred outputs/eval/gar-lite-4b/dlc.json \
  --qa /datasets/DLC/qa.json --class-names /datasets/DLC/class_names.json \
  --base-url http://127.0.0.1:8001/v1 --model llama3.1-8b
```

Use `paradlc` and its corresponding files for ParaDLC. GAR, Ferret and MDVP judges read `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_API_VERSION` and `JUDGE_MODEL` from the environment.

For GAR captions, create `models.json`:

```json
{"models": [{"id": "gar-lite-4b", "prediction_dir": "outputs/eval/gar-lite-4b"}]}
```

```bash
GAR_BENCH_ANNOTATIONS=data/benchmarks/GAR-Bench/annotations \
  python evaluation/run_eval.py gar --stage judge --manifest models.json --output outputs/judge/gar

python evaluation/run_eval.py ferret --stage judge \
  --pred outputs/eval/gar-lite-4b/ferret.json --data-root data/benchmarks

python evaluation/run_eval.py lvis --stage judge \
  --pred outputs/eval/gar-lite-4b/lvis.json --bert /models/all-MiniLM-L6-v2 --no-extract
```

GAR caption scoring requires complete simple/detailed predictions. Ferret needs `Ferret-Bench/ferret_gpt4_data/` references, questions, context and rules. MDVP needs its caption annotations, `annotations/rule.json` and images; use `mdvp` in place of `ferret`. PACO uses the same classification scorer as LVIS.

## Supporting tools

The Bench directories retain independent utilities, while standard inference and judging use `run_eval.py`:

- `DLC-Bench/eval_gpt_with_image.py`: alternative image-aware judge (`--pred`, `--qa`, `--class-names`, `--data-root`).
- `Ferret-Bench/summarize_gpt_review.py` and `MDVP-Bench/summarize_gpt_score.py`: aggregate saved review JSONL with `--dir` and `--save`.
- `GAR-Bench/gar_caption_prompts.json`: original caption-judge prompts and license notice.
- `MDVP-Bench/transfer.py`: historical format conversion (`--output_path`); run from a data workspace with `annotations/`, `data/` and an existing `mdvp_for_gpt4v_eval/` directory.
- `MDVP-Bench/paint_util.py`: annotation helpers; create `debug/` or `save_data/<dataset>/` in the working directory before rendering.

## General-image evaluation

For the current GAR-v2 packages and native GAR-Lite models, serve the model with
the bundled vLLM plugin and connect an upstream
[VLMEvalKit](https://github.com/open-compass/VLMEvalKit) checkout. No weight conversion,
base-model directory, or legacy mask sidecar is needed:

```bash
GAR_MODEL_NAME=GAR-v2-2B GAR_MAX_IMAGES=32 MAX_MODEL_LEN=32768 \
  bash inference/vllm/serve_models.sh gar-v2 outputs/hf/GAR-v2-2B
# Run in another terminal after the service is ready:
python evaluation/VLMEvalKit/run_general_api.py \
  --vlmevalkit-root /path/to/VLMEvalKit --model-name GAR-v2-2B \
  --api-base http://127.0.0.1:8000/v1 --output outputs/eval/gar-v2-2b/general
```

This defaults to all 11 general benchmarks, inference only, with thinking disabled
and 4096 output tokens. `--dry-run` prints the plan without requests; `--datasets`
selects a subset. Use `--mode all --judge MODEL` only after configuring the upstream
judge endpoint and credentials. Serve Lite with `gar-lite` instead of `gar-v2`.
`run_hf_general_region.py` is the legacy multi-service supervisor and still requires
its original pool/judge infrastructure; it is not required by the current model packages.
