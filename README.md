# Grasp Any Region v2: Generalist Multimodal Region Experts at Scale

by
Yuhao Wang,
Haobo Yuan,
Haochen Wang,
Yueyi Sun,
Yunhai Tong,
Lu Qi,
Zhaoxiang Zhang,
Ming-Hsuan Yang, and
Jason Li.

[[Project Page](https://msalab-pku.github.io/projects/Grasp-Any-Region-v2/)] | [[Paper](https://arxiv.org/abs/2612.03255)] | [[GAR-v1 Paper (ICLR'26)](https://arxiv.org/abs/2510.18876)] | [[HuggingFace](https://huggingface.co/collections/laolida-w/grasp-any-region-v2-6b002a71be1352a0fb2ccbd4)] | [[Data Recipe](datasets.md)] | [[GAR-Bench](https://github.com/Haochen-Wang409/Grasp-Any-Region/tree/main/evaluation/GAR-Bench)] | [[Citation](#citation)]

**TL; DR**: Building upon our ICLR'26 **Grasp Any Region (GAR-v1)**, we release **GAR-v2** and **GAR-Lite**:
- **GAR-v2 (Mask-Grounded Expert)** scales mask-conditioned perception and $16\times 16$ *RoI-Aligned Feature Replay* onto native dynamic-resolution **Qwen3.5 (2B / 4B / 9B)** backbones with multi-view audited regional supervision, reaching **75.0** on GAR-Bench-VQA (**94.1** on multi-region Relation) and **75.0** on GAR-Bench-Cap.
- **GAR-Lite (Zero-Intrusion Native MLLM)** transfers GAR-v2's regional expertise into an **unmodified Qwen3.5 (2B / 4B / 9B)** student (`BBox` / `BBox+Crop`) via **two-stage dual-teacher on-policy distillation (OPD)**—reaching **74.3** on GAR-Bench-VQA, **68.4** on DLC-Bench, and **124.5** on MDVP-Bench Macro while maintaining **81.4** across 11 general benchmarks on GAR-Lite-9B (vs. **81.7** on Qwen3.5-9B, only **$-0.3$**) and running natively in standard **vLLM**.

🔥🔥🔥 Built upon **Grasp Any Region (GAR-v1)** accepted by **ICLR 2026**, we now release **GAR-v2 (2B / 4B / 9B)** and **GAR-Lite (2B / 4B / 9B)**!

![](./assets/teaser.png)

> **Abstract.** Multimodal large language models (MLLMs) describe whole images well but remain unreliable
> about specific regions, especially in cluttered scenes or across interacting objects. Our conference work,
> Grasp Any Region (GAR), enables region-level captioning and reasoning via RoI-aligned feature replay.
> However, its training data contains noisy captions, while the model requires custom vision modules and
> suffers from catastrophic forgetting of general skills. In this paper, we address these limitations in two
> steps. First, we present **GAR-v2**, a dedicated expert for mask-based region understanding. We train it
> on a 2M regional dataset built by filtering mislabeled or out-of-mask captions and expanding multi-region
> reasoning data. Then, to avoid custom vision modules and catastrophic forgetting, we distill GAR-v2 into
> an original general-purpose MLLM, **GAR-Lite**, via privileged dual-teacher on-policy distillation.
> GAR-Lite generates responses from boxes and optional crops alone. Frozen GAR-v2 supervises its regional
> outputs with masks and RoI features, and the original MLLM supervises general prompts. On GAR-Bench,
> GAR-v2-9B achieves 75.0% on both VQA and captioning, outperforming GAR-8B by 15.1% and 8.3%, respectively.
> Across 11 general benchmarks, GAR-Lite-9B reaches 81.4%, close to its Qwen3.5-9B backbone at 81.7%, while
> improving by 12.4% to 21.7% on four region benchmarks to closely match its GAR-v2-9B teacher. Together,
> GAR-v2 and GAR-Lite offer a practical path to region-level understanding that is both accurate and general.

## Installation

Run from the repository root with [uv](https://docs.astral.sh/uv/) installed:

```bash
bash setup_env.sh          # HF inference, SFT, evaluation and web demo
bash setup_env.sh '[all]'  # Also install vLLM and the GAR plugin
source .venv/bin/activate
```

Both profiles share the root `.venv` and `uv.lock` (Python 3.12, CUDA 12.9 wheels). Set `GAR_VENV` to use another location. OPD has a [separately pinned environment](train/opd/README.md).

## Model Zoo & Main Results

| Model | Architecture / Input | GAR-VQA | GAR-Cap | DLC-Bench | ParaDLC | Ferret-Bench | MDVP Macro | 11-General Avg. ($\Delta$ Base) | Checkpoint |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GAR-v2-2B** | Qwen3.5-2B + Mask/RoI | 74.5 | 74.0 | 68.0 | 57.8 | 43.7 | 109.8 | 48.1 ($-26.6$) | [🤗 HF](https://huggingface.co/laolida-w/GAR-v2-2B) |
| **GAR-v2-4B** | Qwen3.5-4B + Mask/RoI | 71.9 | **75.0** | 68.3 | 57.6 | 45.4 | 114.7 | 59.9 ($-20.2$) | [🤗 HF](https://huggingface.co/laolida-w/GAR-v2-4B) |
| **GAR-v2-9B** | Qwen3.5-9B + Mask/RoI | **75.0** | **75.0** | 67.9 | 58.2 | 41.7 | 114.4 | 73.1 ($-8.6$) | [🤗 HF](https://huggingface.co/laolida-w/GAR-v2-9B) |
| **GAR-Lite-2B** | Unmodified Qwen3.5-2B (`BBox`/`Crop`) | 67.7 | 70.6 | 61.7 | **58.5** | 42.5 | 110.1 | 73.0 ($-1.7$) | [🤗 HF](https://huggingface.co/laolida-w/GAR-Lite-2B) |
| **GAR-Lite-4B** | Unmodified Qwen3.5-4B (`BBox`/`Crop`) | 73.1 | 70.1 | 65.5 | 58.0 | **47.2** | 114.6 | 79.8 ($-0.3$) | [🤗 HF](https://huggingface.co/laolida-w/GAR-Lite-4B) |
| **GAR-Lite-9B** | Unmodified Qwen3.5-9B (`BBox`/`Crop`) | 74.3 | 70.1 | **68.4** | **58.5** | 46.6 | **124.5** | **81.4** ($-0.3$) | [🤗 HF](https://huggingface.co/laolida-w/GAR-Lite-9B) |

## Inference

### HF

```bash
# GAR-v2: mask input
python inference/hf_inference.py \
  --model-path laolida-w/GAR-v2-4B \
  --image assets/demo_image_1.png --masks assets/demo_mask_1.png \
  --prompt "Describe <Prompt0> in detail."

# GAR-Lite: bounding box in image pixels
python inference/lite_inference.py \
  --model-path laolida-w/GAR-Lite-4B \
  --image assets/demo_image_1.png --bboxes '[[738,669,814,712]]' \
  --mode detailed_caption
```

Model arguments also accept local checkpoint paths. Use `--help` on either script for more options.

The HF runner can also be called directly (no Swift or vLLM installation needed):

```bash
python inference/hf_inference.py \
  --model-path outputs/hf/GAR-v2-2B \
  --image assets/demo_image_1.png --masks assets/demo_mask_1.png \
  --prompt "Describe <Prompt0> in detail."
```

Replace `--model-path` with an HF repository ID to download and load it;
`--revision`, `--cache-dir`, and `--local-files-only` are supported.
In Python, use `GARHF.from_pretrained(model_path, trust_remote_code=True)` from `inference.hf_inference`,
then `model.generate(pil_image, binary_masks, prompt)`. Masks are ordered as
`<Prompt0>`, `<Prompt1>`, etc. Thinking is explicitly disabled.
The script imports the model runtime, mask embedding, RoPE and RoI preprocessing
from the model package, not this repository. You can move `hf_inference.py` anywhere;
the client stays outside exported model directories, which contain only loading-essential files. Dependencies are
maintained outside model packages in `pyproject.toml`.
See [model package contents](train/sft/MODEL_PACKAGE.md)
for required versus optional files.
Loading executes the package's Python code, so only use trusted model packages.
The entrypoint is the standalone GAR client, not Transformers AutoModel.
The `inference/` directory contains only `hf_inference.py` (GAR-v2 masks),
`lite_inference.py` (native GAR-Lite boxes/crops), and `vllm/` (serving and its client).
Both HF scripts are standalone; export templates live under `train/sft/model_code/`.
If torchvision lacks a CUDA ROIAlign kernel for your GPU, the runner warns and
runs only ROIAlign on CPU with unchanged parameters; the model stays on GPU.

### vLLM

Use the main `[all]` environment. Start each model in a separate terminal:

```bash
CUDA_VISIBLE_DEVICES=0 GAR_PORT=8000 GAR_MODEL_NAME=gar-v2 \
  bash inference/vllm/serve_models.sh gar-v2 laolida-w/GAR-v2-4B
CUDA_VISIBLE_DEVICES=1 GAR_PORT=8001 GAR_MODEL_NAME=gar-lite \
  bash inference/vllm/serve_models.sh gar-lite laolida-w/GAR-Lite-4B
```

Endpoints are `http://localhost:8000/v1` and `http://localhost:8001/v1`. Adjust `GPU_MEMORY_UTILIZATION` and `MAX_MODEL_LEN` for your GPUs.

For offline batched GAR-v2 inference:

```bash
python inference/vllm/infer.py laolida-w/GAR-v2-4B \
  --input requests.jsonl --output outputs/answers.jsonl --max-tokens 256
```

JSONL rows contain `image`, `question` and optional COCO `mask_rle` (one RLE or a list); image paths resolve relative to the JSONL file. See [inference/vllm/README.md](inference/vllm/README.md) for API request formatting.

## Web Demo

Use the main `[all]` environment. Set model paths and GPUs in [vllm_services.json](demo/web_demo/vllm_services.json), then run each command in a separate terminal:

```bash
python demo/web_demo/serve_vllm.py gar-v2-4b    # GPU 0, port 8012
python demo/web_demo/serve_vllm.py gar-lite-4b  # GPU 1, port 8014
bash demo/web_demo/run.sh --host 0.0.0.0 --port 7860
```

Open `http://localhost:7860` to upload an image, draw boxes or select SAM masks, and query the models (masks route to GAR-v2; boxes and whole-image queries route to GAR-Lite). For single-GPU HuggingFace execution, run `bash demo/web_demo/run.sh --backend hf --device cuda:0 --port 7860`. See [demo/web_demo/README.md](demo/web_demo/README.md) for details.

## Training

### 1. Data Preparation

All training sets are audited, reformatted, or sampled subsets of existing public datasets (GAR-v1, DAM-1.5M, ImageNet-21K, VCR, Osprey-QA, and Honey-Data-15M). We release a lightweight **Data Recipe & Filtered-Index bundle** (audited keep-indices for DAM / Fine-Grained-456K, LLM-rewritten Osprey `<PromptX>` annotations, and GAR-Lite 90K sampling indices) without redistributing third-party images:

```bash
hf download laolida-w/GAR-v2-Data \
  --repo-type dataset --local-dir data/GAR-v2-Recipe
```

See [datasets.md](datasets.md) for upstream download sources, applying keep-indices via `train/sft/data/apply_audit_indices.py`, directory layouts, and JSON/Parquet schemas.

### 2. Supervised Fine-Tuning (`train/sft/`)

Set model and dataset paths in [gar_v2.yaml](train/sft/configs/gar_v2.yaml) or [gar_lite.yaml](train/sft/configs/gar_lite.yaml), then run on 8 GPUs:

```bash
# Train GAR-v2 mask-grounded expert
bash train/sft/train_gar_v2.sh train/sft/configs/gar_v2.yaml 8

# Train GAR-Lite Stage-1 Cold-Start SFT (Crop50 protocol)
bash train/sft/train_gar_lite.sh train/sft/configs/gar_lite.yaml 8

# Export a GAR-v2 Swift checkpoint to HF / vLLM format
python train/sft/gar_v2/export_hf.py checkpoints/gar_v2_4b/checkpoint-2000 \
  --base-model Qwen/Qwen3.5-4B --output outputs/hf/GAR-v2-4B --copy-weights
```

Weights are copied by default, making the exported directory self-contained for HF upload.
Use `--symlink-weights` only for local use with the source checkpoint retained.
To add or update bundled code in an existing GAR export without touching its weights
or tokenizer, run `python train/sft/gar_v2/export_hf.py --code-only --output outputs/hf/GAR-v2-4B`.
Legacy raw Swift checkpoints must be exported before using the standalone HF client.

See [train/sft/README.md](train/sft/README.md) for input mode switches (`bbox`, `crop`, `bbox_crop`, `mixed`) and offline data preparation utilities.

### 3. Dual-Teacher On-Policy Distillation (`train/opd/`)

See [train/opd/README.md](train/opd/README.md) for setting up the pinned `verl` OPD environment, running Stage-2 dual-teacher distillation (`bash train/opd/train.sh`), and exporting the final student checkpoint.

## Evaluation

See [evaluation/EVALUATION.md](evaluation/EVALUATION.md) for evaluating all regional benchmarks (`GAR-Bench`, `DLC-Bench`, `ParaDLC-Bench`, `Ferret-Bench`, `MDVP-Bench`) via `evaluation/run_eval.py` and the 11 general multimodal benchmarks via `evaluation/VLMEvalKit/`.

## Repository Layout

```text
demo/          # Quick-start CLI scripts and interactive browser demo
inference/     # HF helpers and out-of-tree vLLM plugin
train/sft/     # GAR-v2 & GAR-Lite SFT plugins, configs, data prep and export
train/opd/     # Dual-teacher OPD pipeline and pinned verl environment
evaluation/    # Unified regional runner, judges and VLMEvalKit adapters
assets/        # Example images and masks
```

## Citation

If you find **GAR**, **GAR-v2**, **GAR-Lite**, or **GAR-Bench** helpful in your research, please consider citing:

```bibtex
@misc{wang2026graspregionv2generalist,
  title={Grasp Any Region v2: Generalist Multimodal Region Experts at Scale},
  author={Yuhao Wang and Haobo Yuan and Haochen Wang and Yueyi Sun and Yunhai Tong and Lu Qi and Zhaoxiang Zhang and Ming-Hsuan Yang and Jason Li},
  year={2026},
  eprint={2612.03255},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2612.03255}
}

@inproceedings{wang2026gar,
  title={Grasp Any Region: Towards Precise, Contextual Pixel Understanding for Multimodal LLMs},
  author={Wang, Haochen and Wang, Yuhao and Zhang, Tao and Zhou, Yikang and Li, Yanwei and Wang, Jiacong and Tian, Ye and Meng, Jiahao and Huang, Zilong and Mai, Guangcan and Wang, Anran and Tong, Yunhai and Wang, Zhuochen and Li, Xiangtai and Zhang, Zhaoxiang},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2026}
}
```

## License

This project is licensed under the [Apache-2.0 License](LICENSE).
