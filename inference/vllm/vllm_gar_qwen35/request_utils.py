"""Request builders shared by the GAR scripts and tests (no vLLM import).

Masks are passed through untouched (COCO RLE, arrays or PIL images); the
vLLM processor decodes them, aligns them with the final image size and the
patch grid, derives the boxes and expands the ``<Object{k}>`` placeholders.

Two prompt styles are supported:

* ``swift`` (qwen35_gar_swift_plugin checkpoints): no system prompt and the
  crops sit inside the text, exactly like the training dataset::

      There are some objects I am curious about: <Prompt0>; \\n
      <Prompt0>: <Object0>*256Describe this masked region in detail.

* ``vma`` (VMA ``GARQwen35Model`` checkpoints): system prompt and the crops
  right after ``<|vision_end|>``.
"""

import base64
import io
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

IMAGE_PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"
NO_THINK_PREFIX = "<think>\n\n</think>\n\n"
DEFAULT_QUESTION = "Describe the masked region in detail."
DEFAULT_SYSTEM = "You are a helpful assistant."
SWIFT_REGION_QUESTION = "Describe this masked region in detail."
SWIFT_IMAGE_QUESTION = "Describe this image in detail."
CROP_MODES = ("auto", "single", "full")
PROMPT_STYLES = ("swift", "vma")
_PROMPT_REF_RE = re.compile(r"<Prompt(\d+)>")


def load_json_items(path: str, start_index: int = 0, limit: int | None = None) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        items = json.load(f)
    selected = items[start_index:]
    if limit is not None:
        selected = selected[:limit]
    if not selected:
        raise ValueError(f"No items selected from {path} (start={start_index}, limit={limit}).")
    return selected


def extract_question(item: dict[str, Any]) -> str | None:
    for conv in item.get("conversations", []):
        if conv.get("from") == "human":
            value = conv.get("value", "")
            value = value.replace("<image>\n", "").replace("\n<image>", "").replace("<image>", "").strip()
            return value or None
    return item.get("question")


def default_question(num_regions: int, style: str) -> str:
    if style == "swift":
        return SWIFT_REGION_QUESTION if num_regions else SWIFT_IMAGE_QUESTION
    return DEFAULT_QUESTION


def item_masks(item: dict[str, Any], max_regions: int | None = None) -> list[Any]:
    raw = item.get("mask_rle", item.get("masks"))
    if raw is None:
        return []
    masks = [raw] if isinstance(raw, dict) else list(raw)
    return masks[:max_regions] if max_regions else masks


def crop_placeholder_text(num_regions: int, crop_mode: str = "auto", tokens_per_crop: int = 256) -> str:
    """``auto``: let the processor insert crops; ``single``: one ``<ObjectK>``; ``full``: 256 of them."""
    if crop_mode not in CROP_MODES:
        raise ValueError(f"crop_mode must be one of {CROP_MODES}, got {crop_mode!r}")
    if crop_mode == "auto":
        return ""
    repeat = 1 if crop_mode == "single" else tokens_per_crop
    return "".join(f"<Object{k}>" * repeat for k in range(num_regions))


def swift_region_text(
    question: str,
    num_regions: int,
    crop_mode: str = "single",
    tokens_per_crop: int = 256,
) -> str:
    """User text of the swift training dataset (``Qwen35GARImageDataset``).

    One region and no ``<PromptN>`` in the question follows the single-mask
    branch; otherwise every region gets its own ``<PromptK>: <ObjectK>`` line
    like ``_parse_with_explicit_prompts``.
    """
    if num_regions == 0:
        return question
    repeat = tokens_per_crop if crop_mode == "full" else 1
    referenced = sorted({int(k) for k in _PROMPT_REF_RE.findall(question)})
    regions = referenced or list(range(num_regions))
    if any(k >= num_regions for k in regions):
        raise ValueError(f"Question references {regions} but only {num_regions} masks were given.")
    objects_desc = "There are some objects I am curious about: " + "; ".join(f"<Prompt{k}>" for k in regions) + "; "
    if num_regions == 1 and not referenced:
        return f"{objects_desc}\n<Prompt0>: {'<Object0>' * repeat}{question}"
    lines = "".join(f"<Prompt{k}>: {f'<Object{k}>' * repeat}\n" for k in regions)
    return f"{objects_desc}\n{lines}\n{question}"


def region_text(
    question: str,
    num_regions: int,
    crop_mode: str = "auto",
    tokens_per_crop: int = 256,
    style: str = "vma",
) -> str:
    if crop_mode not in CROP_MODES:
        raise ValueError(f"crop_mode must be one of {CROP_MODES}, got {crop_mode!r}")
    if style == "swift":
        return swift_region_text(question, num_regions, crop_mode, tokens_per_crop)
    if style != "vma":
        raise ValueError(f"style must be one of {PROMPT_STYLES}, got {style!r}")
    return crop_placeholder_text(num_regions, crop_mode, tokens_per_crop) + question


def build_prompt(
    question: str,
    num_regions: int = 0,
    crop_mode: str = "auto",
    tokens_per_crop: int = 256,
    system: str | None = DEFAULT_SYSTEM,
    style: str = "vma",
) -> str:
    user_content = IMAGE_PLACEHOLDER + region_text(question, num_regions, crop_mode, tokens_per_crop, style)
    if style == "swift":
        system = None
    system_turn = f"<|im_start|>system\n{system}<|im_end|>\n" if system else ""
    return (
        f"{system_turn}"
        f"<|im_start|>user\n{user_content}<|im_end|>\n"
        f"<|im_start|>assistant\n{NO_THINK_PREFIX}"
    )


def load_image(path: str) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


def resize_longest_side(image: Image.Image, max_side: int | None) -> tuple[Image.Image, float, bool]:
    if not max_side or max(image.size) <= max_side:
        return image, 1.0, False
    scale = max_side / max(image.size)
    size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    return image.resize(size, Image.BILINEAR), scale, True


def build_offline_request(
    item: dict[str, Any],
    *,
    max_regions: int | None = 1,
    resize_max_side: int | None = None,
    crop_mode: str = "auto",
    tokens_per_crop: int = 256,
    prompt_style: str = "swift",
    question: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build an ``LLM.generate`` request; region data rides on the image item."""
    image = load_image(item["image"])
    original_size = image.size
    image, scale, resized = resize_longest_side(image, resize_max_side)
    masks = item_masks(item, max_regions)
    question = question or extract_question(item) or default_question(len(masks), prompt_style)

    image_item: dict[str, Any] = {"image": image}
    if masks:
        image_item["masks"] = masks
    request = {
        "prompt": build_prompt(question, len(masks), crop_mode, tokens_per_crop, style=prompt_style),
        "multi_modal_data": {"image": image_item},
    }
    meta = {
        "item_id": item.get("id"),
        "image": item["image"],
        "image_name": Path(item["image"]).name,
        "question": question,
        "num_regions": len(masks),
        "resized": resized,
        "resize_scale": scale,
        "original_image_size": list(original_size),
        "final_image_size": list(image.size),
    }
    return request, meta


def image_to_data_url(image: Image.Image, fmt: str = "JPEG", quality: int = 95) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format=fmt, quality=quality)
    mime = "jpeg" if fmt.upper() == "JPEG" else fmt.lower()
    return f"data:image/{mime};base64,{base64.b64encode(buffer.getvalue()).decode()}"


def file_to_data_url(path: str) -> str:
    """Original encoded bytes, so the server decodes the same pixels as training."""
    with Image.open(path) as image:
        fmt = (image.format or "JPEG").lower()
    with open(path, "rb") as f:
        data = f.read()
    return f"data:image/{fmt};base64,{base64.b64encode(data).decode()}"


def to_json_mask(mask: Any) -> Any:
    """Make a mask JSON-serializable for ``mm_processor_kwargs`` (RLE preferred)."""
    if isinstance(mask, dict):
        counts = mask["counts"]
        if isinstance(counts, bytes):
            counts = counts.decode("ascii")
        return {"size": list(mask["size"]), "counts": counts}
    arr = np.asarray(mask).astype(bool)
    try:
        from pycocotools import mask as mask_utils

        rle = mask_utils.encode(np.asfortranarray(arr.astype(np.uint8)))
        return {"size": list(rle["size"]), "counts": rle["counts"].decode("ascii")}
    except ImportError:
        return arr.astype(np.uint8).tolist()


def build_chat_request(
    item: dict[str, Any],
    *,
    max_regions: int | None = 1,
    resize_max_side: int | None = None,
    crop_mode: str = "auto",
    tokens_per_crop: int = 256,
    prompt_style: str = "swift",
    question: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Return ``(messages, extra_body, meta)`` for the OpenAI chat completions API.

    The server's chat template supplies the turns; for ``vma`` checkpoints it
    adds no system prompt either, which differs from ``build_prompt``.
    """
    image = load_image(item["image"])
    original_size = image.size
    image, scale, resized = resize_longest_side(image, resize_max_side)
    masks = item_masks(item, max_regions)
    question = question or extract_question(item) or default_question(len(masks), prompt_style)
    text = region_text(question, len(masks), crop_mode, tokens_per_crop, prompt_style)

    messages = [{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": image_to_data_url(image) if resized else file_to_data_url(item["image"])}},
            {"type": "text", "text": text},
        ],
    }]
    extra_body: dict[str, Any] = {"chat_template_kwargs": {"enable_thinking": False}}
    if masks:
        extra_body["mm_processor_kwargs"] = {
            "gar_regions": {"masks": [to_json_mask(m) for m in masks]}
        }
    meta = {
        "item_id": item.get("id"),
        "image": item["image"],
        "question": question,
        "num_regions": len(masks),
        "resized": resized,
        "resize_scale": scale,
        "original_image_size": list(original_size),
        "final_image_size": list(image.size),
    }
    return messages, extra_body, meta


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), q)) if values else 0.0


def summarize_latencies(name: str, values: list[float]) -> None:
    if not values:
        print(f"[summary] {name}_count=0")
        return
    print(
        f"[summary] {name}: count={len(values)} avg={np.mean(values):.4f}s "
        f"p50={percentile(values, 50):.4f}s p90={percentile(values, 90):.4f}s "
        f"p99={percentile(values, 99):.4f}s max={np.max(values):.4f}s"
    )
