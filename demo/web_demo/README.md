# Interactive Web Demo (`demo/web_demo/`)

Browser-based FastAPI demo supporting region selection (bounding boxes or SAM masks), single-region captioning, region VQA, multi-region relational reasoning, and whole-image VQA.

- **Mask prompts** route to **GAR-v2**.
- **Bounding-box prompts** and **whole-image queries** route to **GAR-Lite**.

## 1. vLLM Backend (Recommended)

Requires the `[all]` environment (`bash setup_env.sh '[all]'`). Configure model checkpoints, GPUs, and ports in [vllm_services.json](vllm_services.json), then start each service in a separate terminal:

```bash
python demo/web_demo/serve_vllm.py gar-v2-4b    # GPU 0, port 8012
python demo/web_demo/serve_vllm.py gar-lite-4b  # GPU 1, port 8014
bash demo/web_demo/run.sh --host 0.0.0.0 --port 7860
```

Pass `--dry-run` to `serve_vllm.py` to inspect the resolved `vllm serve` command before launching.

## 2. HuggingFace Backend (Single GPU)

Requires only the default environment (`bash setup_env.sh`):

```bash
bash demo/web_demo/run.sh --backend hf --device cuda:0 --host 0.0.0.0 --port 7860
```

GAR-v2 uses the self-contained HF package, including its bundled model code;
raw ms-swift checkpoints must first be exported with
`python train/sft/gar_v2/export_hf.py CHECKPOINT --output MODEL_DIR --base-model BASE_MODEL`.
GAR-Lite remains a native Qwen3.5 HF model. Override HF repo IDs with local paths:

```bash
bash demo/web_demo/run.sh --backend hf --device cuda:0 --no-sam \
  --gar-v2-2b outputs/hf/GAR-v2-2B \
  --gar-v2-4b outputs/hf/GAR-v2-4B \
  --gar-lite-4b /path/to/GAR-Lite-4B
```

The `--gar-*` flags also accept HF repo IDs. GAR-v2 model code is loaded only
from the selected package, never from `train/sft/gar_v2/`.

## 3. UI Preview Mode (No GPU)

To inspect the frontend without loading model weights:

```bash
bash demo/web_demo/run.sh --ui-only --port 7860
```

Open `http://localhost:7860` in your browser. Run `bash demo/web_demo/run.sh --help` for all CLI flags (including optional interactive SAM segmentation checkpoint configuration).
