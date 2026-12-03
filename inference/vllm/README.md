# vLLM Plugin & Serving (`inference/vllm/`)

`vllm_gar_qwen35` is an out-of-tree vLLM plugin (`vllm.general_plugins`) enabling native vLLM online serving and offline batched inference for exported **GAR-v2** (`GAR_Qwen35`) checkpoints, alongside standard vLLM serving for **GAR-Lite**.

Install via the `[all]` profile from the repository root:

```bash
bash setup_env.sh '[all]'
source .venv/bin/activate
```

## Online Serving (OpenAI-Compatible API)

```bash
# GAR-v2 (mask + RoI replay; requires exported HF/vLLM directory)
CUDA_VISIBLE_DEVICES=0 GAR_PORT=8000 GAR_MODEL_NAME=gar-v2 \
  bash inference/vllm/serve_models.sh gar-v2 laolida-w/GAR-v2-4B

# GAR-Lite (unmodified Qwen3.5; allows original image + crop)
CUDA_VISIBLE_DEVICES=1 GAR_PORT=8001 GAR_MODEL_NAME=gar-lite \
  bash inference/vllm/serve_models.sh gar-lite laolida-w/GAR-Lite-4B
```

Key environment variables supported by [serve.sh](serve.sh): `GAR_HOST`, `GAR_PORT`, `GAR_MODEL_NAME`, `GAR_MAX_IMAGES`, `TP`, `DP`, `API_SERVER_COUNT`, `MAX_MODEL_LEN`, `MAX_NUM_BATCHED_TOKENS`, `MAX_NUM_SEQS`, `GPU_MEMORY_UTILIZATION`.

### Sending GAR-v2 Mask Requests

GAR-v2 expects COCO RLE masks under `mm_processor_kwargs.gar_regions`. Use `vllm_gar_qwen35.request_utils.build_chat_request` to build the OpenAI `/v1/chat/completions` payload:

```python
from vllm_gar_qwen35.request_utils import build_chat_request

payload = build_chat_request(
    image=pil_image,
    masks=[mask_rle_dict],
    question="Describe <Prompt0> in detail.",
    model="gar-v2",
)
# Send payload["messages"] and payload["extra_body"] to http://localhost:8000/v1/chat/completions
```

Note: GAR feature replay requires one image per request (`GAR_MAX_IMAGES=1`); prefix caching is disabled by default in `serve.sh`.

## Offline Batched Inference

```bash
# Batch JSONL / JSON array
python inference/vllm/infer.py laolida-w/GAR-v2-4B \
  --input requests.jsonl --output outputs/answers.jsonl --max-tokens 256

# Single image + COCO RLE JSON
python inference/vllm/infer.py laolida-w/GAR-v2-4B \
  --image assets/demo_image_1.png --mask-rle mask.json --question "Describe <Prompt0> in detail."
```

Each JSONL row has the form:

```json
{"id": "sample_0", "image": "relative/or/abs.jpg", "mask_rle": {"size": [480, 640], "counts": "..."}, "question": "Describe <Prompt0> in detail."}
```

`mask_rle` (alias `masks`) accepts a single RLE dict or a list of RLE dicts. Omit it for whole-image inference.

### GPU compatibility

If the installed torchvision wheel lacks kernels for your GPU and RoIAlign reports
`no kernel image is available`, set `GAR_ROI_ALIGN_BACKEND=torch` for either
offline inference or serving. This uses torchvision's tensor RoIAlign on the
same GPU with the same sampling settings. The default is `native`; the tensor
path may use more memory and be slower, and depends on torchvision's internal
`_roi_align` implementation (validated with the root environment's torchvision 0.28).

CUDA error 803 can also occur when an old `/usr/local/cuda/compat` driver library
shadows the host driver. On hosts with the matching native driver under
`/lib/x86_64-linux-gnu`, launch with
`LD_LIBRARY_PATH=/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH`.
