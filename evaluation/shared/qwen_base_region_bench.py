#!/usr/bin/env python3
"""Single-GPU Qwen base-model inference for DLC-Bench and GAR-Bench.

This script keeps the benchmark IO format from ``infer_bench.py`` but uses a
plain Qwen VLM, without GAR visual-prompt / ROI replay.

Three region prompting modes are supported:

  bbox:
    Feed the original image and express each region as a Qwen-style bbox in
    text. Coordinates default to integer xyxy normalized to 0-1000.
    DLC prompt: "Describe the [x1, y1, x2, y2] region in detail."
    GAR prompt: replace every <PromptN> with the corresponding bbox.

  crop:
    Feed the full image first, then cropped region images, matching
    train/sft/gar_lite/dataset.py training samples.

  bbox_crop:
    Feed the full image and its region crop, retaining bbox coordinates
    relative to the full image in the instruction. Legacy layout is DLC only;
    original_crop also preserves GAR questions and labels multiple crops.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from tqdm import tqdm


DEFAULT_MODEL_PATH = Path("laolida-w/GAR-Lite-4B")
EVAL_ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_ROOT = EVAL_ROOT.parent / "data" / "benchmarks"
DLC_ROOT = BENCHMARK_ROOT / "DLCBench"
GARBENCH_ANN = BENCHMARK_ROOT / "GAR-Bench" / "annotations"
FERRET_ROOT = BENCHMARK_ROOT / "Ferret-Bench"
MDVP_ROOT = BENCHMARK_ROOT / "MDVP-Bench"
TEST_DATA_ROOT = EVAL_ROOT.parent / "test_data"
COCO_ROOT = Path(os.environ.get("COCO_ROOT", "data/coco"))
DEFAULT_OUTPUT_ROOT = EVAL_ROOT / "output"

BENCH_DEFAULTS = {
    "paradlc": (
        str(BENCHMARK_ROOT / "ParaDLC-Bench" / "annotations" / "annotations.json"),
        str(BENCHMARK_ROOT / "ParaDLC-Bench" / "annotations" / "images"),
        256,
    ),
    "dlc": (
        str(DLC_ROOT / "annotations.json"),
        str(DLC_ROOT),
        256,
    ),
    "gar_vqa": (
        str(GARBENCH_ANN / "GAR-Bench-VQA.json"),
        str(GARBENCH_ANN),
        1024,
    ),
    "gar_simple": (
        str(GARBENCH_ANN / "GAR-Bench-Caption-Simple.json"),
        str(GARBENCH_ANN),
        1024,
    ),
    "gar_detailed": (
        str(GARBENCH_ANN / "GAR-Bench-Caption-Detailed.json"),
        str(GARBENCH_ANN),
        1024,
    ),
    "ferret": (
        str(FERRET_ROOT / "annotations" / "box_refer_caption.json"),
        str(FERRET_ROOT / "annotations" / "coco" / "val2017"),
        1024,
    ),
    "mdvp": (
        str(MDVP_ROOT / "annotations" / "mdvp_caption_mask.json"),
        str(MDVP_ROOT),
        1024,
    ),
    "paco": (
        str(TEST_DATA_ROOT / "MDVP-PACO" / "paco_val_1k_category.json"),
        str(COCO_ROOT),
        1024,
    ),
    "lvis": (
        str(TEST_DATA_ROOT / "MDVP-LVIS" / "lvis_val_1k_category.json"),
        str(COCO_ROOT),
        1024,
    ),
}
GAR_BENCHES = ("gar_vqa", "gar_simple", "gar_detailed")
REGION_CAPTION_BENCHES = ("dlc", "paradlc", "ferret", "mdvp", "paco", "lvis")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bench",
        nargs="+",
        required=True,
        choices=("dlc", "paradlc", "gar", "ferret", "mdvp", "paco", "lvis", "gar_vqa", "gar_simple", "gar_detailed"),
        help="'gar' expands to gar_vqa, gar_simple and gar_detailed.",
    )
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--anno-file", default=None, help="Only valid when one resolved bench is run.")
    parser.add_argument("--image-folder", default=None, help="Only valid when one resolved bench is run.")
    parser.add_argument("--region-mode", choices=("bbox", "crop", "bbox_crop"), default="bbox")
    parser.add_argument("--bbox-crop-prompt", choices=("legacy", "original_crop"), default="legacy",
                        help="bbox_crop layout; original_crop supports all benches with labeled crops.")
    parser.add_argument(
        "--bbox-format",
        choices=("qwen", "xyxy", "norm_xyxy"),
        default="qwen",
        help="'qwen' is integer xyxy normalized to 0-1000. 'xyxy' is pixel coordinates.",
    )
    parser.add_argument("--region-prompt", choices=("gar", "question"), default="gar",
                        help="ferret/mdvp instruction: fixed describe prompt or the bench question.")
    parser.add_argument("--class-prompt", choices=("osprey", "describe"), default="describe",
                        help="paco/lvis instruction: detailed caption (training-aligned; category is "
                             "extracted at judge time) or Osprey's short category question.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--save-every", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--max-model-len", type=int, default=32768)
    # Defaults match swift SFT (IMAGE_MAX_TOKEN_NUM=4352, qwen_vl_utils min 4 tokens, 32px tokens).
    parser.add_argument("--max-pixels", type=int, default=4352 * 32 * 32)
    parser.add_argument("--min-pixels", type=int, default=4 * 32 * 32)
    parser.add_argument("--max-images-per-prompt", type=int, default=32)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.4)
    parser.add_argument("--max-num-seqs", type=int, default=0)
    parser.add_argument("--tokenizer-path", type=Path, default=None)
    parser.add_argument(
        "--backend",
        choices=("vllm", "hf"),
        default="vllm",
        help="Use HF transformers for native Qwen3.5 checkpoints that vLLM cannot parse.",
    )
    parser.add_argument(
        "--empty-think",
        choices=("auto", "keep", "strip"),
        default="auto",
        help="Whether to keep the template's '<think>\\n\\n</think>\\n\\n' generation prefix. 'auto' reads "
             "args.json in the model dir: 'empty_think_prefix' (OPD exports), else swift's "
             "'add_non_thinking_prefix'; falls back to 'strip'. Must match training, otherwise models "
             "trained with the prefix may emit only an empty think block.",
    )
    parser.add_argument(
        "--keep-empty-think",
        action="store_const",
        const="keep",
        dest="empty_think",
        help="Alias of --empty-think keep.",
    )
    args = parser.parse_args()
    if args.region_mode == "bbox_crop" and args.bench != ["dlc"] and args.bbox_crop_prompt == "legacy":
        parser.error("Legacy bbox_crop supports --bench dlc only; use --bbox-crop-prompt original_crop")
    if args.bbox_crop_prompt == "original_crop" and (args.region_mode != "bbox_crop" or args.bbox_format != "qwen"):
        parser.error("--bbox-crop-prompt original_crop requires --region-mode bbox_crop --bbox-format qwen")
    args.keep_empty_think = resolve_keep_empty_think(args.model_path, args.empty_think)
    return args


def resolve_keep_empty_think(model_path: Path, mode: str) -> bool:
    if mode != "auto":
        return mode == "keep"
    args_file = Path(model_path) / "args.json"
    if args_file.is_file():
        meta = json.loads(args_file.read_text())
        for key in ("empty_think_prefix", "add_non_thinking_prefix"):
            if isinstance(meta.get(key), bool):
                print(f"[empty-think] {key}={meta[key]} from {args_file}")
                return meta[key]
    # Released checkpoints may omit training args. Preserve their own template
    # instead of imposing the private bbox-training protocol on every export.
    print(f"[empty-think] no alignment info in {args_file}, preserving checkpoint template")
    return True


def expand_benches(groups: Sequence[str]) -> List[str]:
    benches: List[str] = []
    for group in groups:
        if group in REGION_CAPTION_BENCHES or group in GAR_BENCHES:
            benches.append(group)
        elif group == "gar":
            benches.extend(GAR_BENCHES)
    deduped: List[str] = []
    for bench in benches:
        if bench not in deduped:
            deduped.append(bench)
    return deduped


def resolve_output_path(output: Optional[Path], model_name: str, bench: str, total: int, mode: str) -> Path:
    if output is None:
        return DEFAULT_OUTPUT_ROOT / model_name / f"{bench}.json"
    if output.suffix and total == 1:
        return output
    if output.suffix:
        return output.with_name(f"{output.stem}_{mode}_{bench}{output.suffix}")
    return output / model_name / f"{bench}.json"


def build_vllm_engine(args: argparse.Namespace, max_new_tokens: int):
    from vllm import LLM, SamplingParams

    engine_kwargs = dict(
        model=str(args.model_path),
        trust_remote_code=True,
        dtype="bfloat16",
        tensor_parallel_size=1,
        seed=getattr(args, "seed", 0),
        enforce_eager=getattr(args, "enforce_eager", False),
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        limit_mm_per_prompt={"image": args.max_images_per_prompt},
        mm_processor_kwargs={"max_pixels": args.max_pixels},
    )
    if args.tokenizer_path:
        engine_kwargs["tokenizer"] = str(args.tokenizer_path)
    if args.max_num_seqs > 0:
        engine_kwargs["max_num_seqs"] = args.max_num_seqs
    llm = LLM(**engine_kwargs)
    tokenizer = llm.get_tokenizer()
    llm._gar_no_think_chat_template = None if args.keep_empty_think else remove_empty_think_from_chat_template(
        getattr(tokenizer, "chat_template", None)
    )
    sampling = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)
    return llm, sampling


def build_hf_engine(args: argparse.Namespace, max_new_tokens: int):
    import torch
    from transformers import AutoProcessor
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5ForConditionalGeneration,
    )

    processor = AutoProcessor.from_pretrained(str(args.model_path), trust_remote_code=True)
    patched_template = None if args.keep_empty_think else remove_empty_think_from_chat_template(
        getattr(processor.tokenizer, "chat_template", None)
    )
    if patched_template:
        processor.tokenizer.chat_template = patched_template
        if hasattr(processor, "chat_template"):
            processor.chat_template = patched_template
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(args.model_path),
        torch_dtype=torch.bfloat16,
    ).to("cuda:0").eval()
    return {"model": model, "processor": processor, "max_new_tokens": max_new_tokens}, None


def build_engine(args: argparse.Namespace, max_new_tokens: int):
    if args.backend == "hf":
        return build_hf_engine(args, max_new_tokens)
    return build_vllm_engine(args, max_new_tokens)


def smart_resize(height: int, width: int, factor: int, min_pixels: int, max_pixels: int) -> Tuple[int, int]:
    """qwen_vl_utils.vision_process.smart_resize (kept local: the eval env may lack qwen_vl_utils)."""
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = math.floor(height / beta / factor) * factor
        w_bar = math.floor(width / beta / factor) * factor
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def image_part(image: Image.Image, args: argparse.Namespace) -> Dict[str, Any]:
    # Same resize as swift SFT (qwen_vl_utils.fetch_image), so neither backend's
    # processor applies a different pixel cap.
    height, width = smart_resize(
        image.height, image.width, factor=32, min_pixels=args.min_pixels, max_pixels=args.max_pixels
    )
    if (width, height) != image.size:
        image = image.resize((width, height))
    return {"type": "image_pil", "image_pil": image}


def text_part(text: str) -> Dict[str, str]:
    # Training bbox samples are serialized as "<image>\n" + user text. Qwen's
    # multimodal chat template otherwise places text immediately after
    # <|vision_end|>, so keep the newline explicit here.
    if not text.startswith("\n"):
        text = "\n" + text
    return {"type": "text", "text": text}


def remove_empty_think_from_chat_template(template: Optional[str]) -> Optional[str]:
    """Remove Qwen3.5's no-thinking placeholder from generation prompts.

    Some Qwen3.5 templates emit an empty block when thinking is disabled:
    ``<|im_start|>assistant\n<think>\n\n</think>\n\n``. The bbox training data
    starts assistant targets immediately after ``<|im_start|>assistant\n``, so
    eval must not insert that placeholder.
    """
    if not template:
        return template
    old = """    {%- if enable_thinking is defined and enable_thinking is true %}
        {{- '<think>\\n' }}
    {%- else %}
        {{- '<think>\\n\\n</think>\\n\\n' }}
    {%- endif %}
"""
    if old in template:
        return template.replace(old, "")
    return template.replace("{{- '<think>\\n\\n</think>\\n\\n' }}", "")


def crop_region_prompt() -> str:
    return (
        "The first image is the full scene; the second image is a cropped "
        "region from it. Describe the cropped region in detail."
    )


def crop_relation_prompt() -> str:
    return (
        "The first image is the full scene; the following images are cropped "
        "regions from it in order. Describe the requested cropped region(s) "
        "and their relationship in detail."
    )


def clean_generation_text(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"</?think>", "", text, flags=re.IGNORECASE)
    return text.strip()


def infer_hf_batch(engine: Dict[str, Any], batch: Sequence[List[Dict[str, Any]]]) -> List[str]:
    import torch

    model = engine["model"]
    processor = engine["processor"]
    max_new_tokens = engine["max_new_tokens"]
    captions: List[str] = []
    for content in batch:
        try:
            hf_content = []
            for part in content:
                if part["type"] == "image_pil":
                    hf_content.append({"type": "image", "image": part["image_pil"]})
                elif part["type"] == "text":
                    hf_content.append({"type": "text", "text": part["text"]})
            messages = [{"role": "user", "content": hf_content}]
            inputs = processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
                enable_thinking=False,
            ).to(model.device)
            with torch.no_grad():
                generated = model.generate(
                    **inputs,
                    do_sample=False,
                    max_new_tokens=max_new_tokens,
                )
            trimmed = [out[len(inp):] for inp, out in zip(inputs["input_ids"], generated)]
            text = processor.batch_decode(
                trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0]
            captions.append(clean_generation_text(text))
        except Exception as exc:
            print(f"[warn] skip one request ({exc})")
            captions.append("")
    return captions


def infer_batch(llm, sampling, batch: Sequence[List[Dict[str, Any]]], backend: str) -> List[str]:
    if not batch:
        return []
    if backend == "hf":
        return infer_hf_batch(llm, batch)
    chat_kwargs = {"chat_template_kwargs": {"enable_thinking": False}}
    patched_template = getattr(llm, "_gar_no_think_chat_template", None)
    if patched_template:
        chat_kwargs["chat_template"] = patched_template
    conversations = [[{"role": "user", "content": content}] for content in batch]
    try:
        outputs = llm.chat(conversations, sampling_params=sampling, use_tqdm=False, **chat_kwargs)
        return [clean_generation_text(out.outputs[0].text) for out in outputs]
    except Exception as exc:
        print(f"[warn] batch of {len(batch)} failed ({exc}); retrying one-by-one")

    results: List[str] = []
    for content in batch:
        try:
            out = llm.chat(
                [{"role": "user", "content": content}],
                sampling_params=sampling,
                use_tqdm=False,
                **chat_kwargs,
            )
            results.append(clean_generation_text(out[0].outputs[0].text))
        except Exception as exc:
            print(f"[warn] skip one request ({exc})")
            results.append("")
    return results


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=4, ensure_ascii=False)
    tmp.replace(path)


def load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def decode_compressed_counts(counts: Any) -> List[int]:
    if isinstance(counts, list):
        return [int(x) for x in counts]
    if isinstance(counts, bytes):
        counts = counts.decode("ascii")
    if not isinstance(counts, str):
        raise TypeError(f"Unsupported COCO RLE counts type: {type(counts)}")

    decoded: List[int] = []
    pos = 0
    while pos < len(counts):
        value = 0
        shift = 0
        while True:
            c = ord(counts[pos]) - 48
            pos += 1
            value |= (c & 0x1F) << shift
            shift += 5
            if not (c & 0x20):
                if c & 0x10:
                    value |= -1 << shift
                break
        if len(decoded) > 2:
            value += decoded[-2]
        decoded.append(int(value))
    return decoded


def rle_bbox(rle: Dict[str, Any]) -> Tuple[int, int, int, int]:
    height, width = [int(v) for v in rle["size"]]
    try:
        import pycocotools.mask as mask_util

        mask = np.asarray(mask_util.decode(rle), dtype=np.uint8)
        coords = np.argwhere(mask)
        if coords.size > 0:
            y_min, x_min = coords.min(axis=0)
            y_max, x_max = coords.max(axis=0)
            return int(x_min), int(y_min), int(x_max), int(y_max)
    except Exception as exc:
        print(f"[warn] pycocotools bbox decode failed ({exc}); falling back to local RLE decoder")

    counts = decode_compressed_counts(rle["counts"])
    pos = 0
    value = 0
    x_min, y_min = width, height
    x_max, y_max = -1, -1
    for run in counts:
        run = int(run)
        if value == 1 and run > 0:
            start = pos
            end = pos + run - 1
            x0, y0 = divmod(start, height)
            x1, y1 = divmod(end, height)
            x_min = min(x_min, x0)
            x_max = max(x_max, x1)
            if x0 == x1:
                y_min = min(y_min, y0)
                y_max = max(y_max, y1)
            else:
                y_min = 0
                y_max = height - 1
        pos += run
        value = 1 - value
    if x_max < x_min or y_max < y_min:
        return 0, 0, width - 1, height - 1
    return x_min, y_min, x_max, y_max


def segmentation_bbox(segmentation: Any, image: Image.Image) -> Tuple[int, int, int, int]:
    """Return xyxy bbox for polygon/list segmentation without decoding a mask."""
    polygons = segmentation
    if isinstance(polygons, dict) and "counts" in polygons:
        return rle_bbox(polygons)
    if not isinstance(polygons, list):
        return 0, 0, image.width - 1, image.height - 1
    if polygons and all(isinstance(x, (int, float)) for x in polygons):
        polygons = [polygons]
    xs: List[float] = []
    ys: List[float] = []
    for poly in polygons:
        if not isinstance(poly, list):
            continue
        coords = [float(x) for x in poly]
        xs.extend(coords[0::2])
        ys.extend(coords[1::2])
    if not xs or not ys:
        return 0, 0, image.width - 1, image.height - 1
    x1 = max(0, min(image.width - 1, int(round(min(xs)))))
    y1 = max(0, min(image.height - 1, int(round(min(ys)))))
    x2 = max(0, min(image.width - 1, int(round(max(xs)))))
    y2 = max(0, min(image.height - 1, int(round(max(ys)))))
    return x1, y1, x2, y2


def coco_xywh_to_xyxy(bbox: Sequence[float], image: Image.Image) -> Tuple[int, int, int, int]:
    x, y, w, h = [float(v) for v in bbox]
    x1 = max(0, min(image.width - 1, int(round(x))))
    y1 = max(0, min(image.height - 1, int(round(y))))
    x2 = max(0, min(image.width - 1, int(round(x + w - 1))))
    y2 = max(0, min(image.height - 1, int(round(y + h - 1))))
    return x1, y1, x2, y2


def format_bbox(bbox: Tuple[int, int, int, int], image: Image.Image, mode: str) -> str:
    x1, y1, x2, y2 = bbox
    if mode == "qwen":
        vals = (
            round(x1 / image.width * 1000),
            round(y1 / image.height * 1000),
            round(x2 / image.width * 1000),
            round(y2 / image.height * 1000),
        )
        vals = tuple(max(0, min(1000, int(v))) for v in vals)
        return f"[{vals[0]}, {vals[1]}, {vals[2]}, {vals[3]}]"
    if mode == "norm_xyxy":
        vals = (x1 / image.width, y1 / image.height, x2 / image.width, y2 / image.height)
        return "[" + ", ".join(f"{v:.4f}" for v in vals) + "]"
    return f"[{x1}, {y1}, {x2}, {y2}]"


def format_region_ref(prompt_idx: int, bbox: Tuple[int, int, int, int], image: Image.Image, mode: str) -> str:
    return f"<Prompt{prompt_idx}>:<bbox>{format_bbox(bbox, image, mode)}</bbox>"


def crop_region(image: Image.Image, bbox: Tuple[int, int, int, int], pad: int = 0) -> Image.Image:
    x1, y1, x2, y2 = bbox
    x1 = max(0, x1 - pad)
    y1 = max(0, y1 - pad)
    x2 = min(image.width - 1, x2 + pad)
    y2 = min(image.height - 1, y2 + pad)
    if x2 <= x1 or y2 <= y1:
        return image.copy()
    return image.crop((x1, y1, x2 + 1, y2 + 1)).convert("RGB")


def gar_question(bench: str, item: Dict[str, Any]) -> str:
    if bench == "gar_vqa":
        q = f"Question: {item['question']}\nOptions:"
        for op in item["choices"]:
            q += f"\n{op}"
        q += "\nAnswer with the correct option's letter directly."
        return q
    if bench == "gar_simple":
        return item["question"]
    if bench == "gar_detailed":
        return "Describe <Prompt0> in detail, including the relationship with <Prompt1>."
    raise NotImplementedError(bench)


def region_caption_question(
    bench: str,
    item: Dict[str, Any],
    region_prompt: str = "gar",
    class_prompt: str = "describe",
) -> str:
    """Mirrors gar_infer_bench.region_caption_instruction, with the region
    referenced as <Prompt0> (expanded to <Prompt0>:<bbox>[...]</bbox> later)."""
    if bench == "ferret" and region_prompt == "question":
        text = str(item.get("text") or "").replace("<region>", "<Prompt0>")
        if text:
            return text
    if bench == "mdvp" and region_prompt == "question":
        question = str(item.get("question") or "").strip()
        if question:
            return question.replace("each marked region", "<Prompt0>")
    if bench in {"paco", "lvis"} and class_prompt == "osprey":
        return "What is the category of <Prompt0>? Using only one word or phrase."
    return "Describe <Prompt0> in detail."


def resolve_image_path(path_or_name: str, image_folder: str, bench: str) -> str:
    p = Path(path_or_name)
    if p.is_absolute() and p.exists():
        return str(p)

    folder = Path(image_folder)
    candidates: List[Path] = []
    if p.is_absolute():
        candidates.append(folder / p.name)
        parts = p.parts
        if "data" in parts:
            rel = Path(*parts[parts.index("data") + 1:])
            candidates.append(folder / "data" / rel)
            candidates.append(folder / rel)
    else:
        candidates.append(folder / p)
        if bench in {"paco", "lvis"}:
            split_order = ["val2017", "train2017", "unlabeled2017"] if bench == "lvis" else ["train2017", "val2017", "unlabeled2017"]
            if folder.name in {"train2017", "val2017", "unlabeled2017"}:
                candidates.extend(folder.parent / split / p for split in split_order)
            else:
                candidates.extend(folder / split / p for split in split_order)
        candidates.extend([
            folder / "images" / p,
            folder / "val2017" / p,
            folder / "train2017" / p,
            folder / "coco" / "val2017" / p,
            folder / "coco" / "train2017" / p,
            folder / "annotations" / "images" / p,
        ])
        if bench == "ferret":
            candidates.append(FERRET_ROOT / "annotations" / "coco" / "val2017" / p)

    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return str(candidates[0] if candidates else p)


def load_per_image_region_items(
    bench: str,
    anno_file: str,
    image_folder: str,
    region_prompt: str = "gar",
    class_prompt: str = "describe",
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    with open(anno_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    items: List[Dict[str, Any]] = []
    for image_idx, image_item in enumerate(data):
        if limit is not None and len(items) >= limit:
            return items
        image_id = image_item.get("id", image_idx)
        image_path = resolve_image_path(image_item["file_name"], image_folder, bench)
        categories = image_item.get("categories") or []
        for region_idx, ann in enumerate(image_item.get("annotations", [])):
            if limit is not None and len(items) >= limit:
                return items
            category_name = categories[region_idx] if region_idx < len(categories) else None
            raw = {
                "image": {
                    "id": image_id,
                    "file_name": image_item.get("file_name"),
                    "height": image_item.get("height"),
                    "width": image_item.get("width"),
                },
                "annotation": ann,
                "category_name": category_name,
                "region_index": region_idx,
            }
            items.append({
                "key": f"{image_id}_{region_idx}",
                "image_path": image_path,
                "bboxes": [],
                "question": region_caption_question(bench, raw, region_prompt, class_prompt),
                "raw": raw,
            })
    return items


def load_items(
    bench: str,
    anno_file: str,
    image_folder: str,
    limit: Optional[int],
    region_prompt: str = "gar",
    class_prompt: str = "describe",
) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    if bench == "dlc":
        with open(anno_file, "r", encoding="utf-8") as f:
            coco_data = json.load(f)
        images_by_id = {img["id"]: img for img in coco_data.get("images", [])}
        for ann in coco_data.get("annotations", []):
            if limit is not None and len(items) >= limit:
                return items
            ann_id = ann["id"]
            img_info = images_by_id[ann["image_id"]]
            image_path = Path(image_folder) / "images" / img_info["file_name"]
            if not image_path.exists():
                image_path = Path(image_folder) / img_info["file_name"]
            with Image.open(image_path) as image:
                bbox = coco_xywh_to_xyxy(ann["bbox"], image)
            items.append({
                "key": str(ann_id),
                "image_path": str(image_path),
                "bboxes": [bbox],
                "question": None,
                "raw": None,
            })
    elif bench == "paradlc":
        with open(anno_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        for image_item in data:
            if limit is not None and len(items) >= limit:
                return items
            image_path = resolve_image_path(image_item["file_name"], image_folder, bench)
            for annotation in image_item["annotations"]:
                if limit is not None and len(items) >= limit:
                    return items
                items.append({
                    "key": f"{image_item['image_id']}_{annotation['index']}",
                    "image_path": image_path,
                    "bboxes": [rle_bbox(annotation["mask_rle"])],
                    "question": None,
                    "raw": None,
                })
    elif bench in GAR_BENCHES:
        with open(anno_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        for idx, item in enumerate(data):
            if limit is not None and len(items) >= limit:
                return items
            image_name = item.get("image") or item.get("image_path")
            image_path = Path(str(image_name))
            if not image_path.is_absolute():
                image_path = Path(image_folder) / image_path
            mask_field = item.get("mask_rles") or item.get("mask_rle") or []
            if isinstance(mask_field, dict):
                mask_field = [mask_field]
            items.append({
                "key": str(idx),
                "image_path": str(image_path),
                "bboxes": [rle_bbox(rle) for rle in mask_field],
                "question": gar_question(bench, item),
                "raw": item,
            })
    elif bench == "ferret":
        with open(anno_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        for idx, item in enumerate(data):
            if limit is not None and len(items) >= limit:
                return items
            image_path = resolve_image_path(item["image"], image_folder, bench)
            with Image.open(image_path) as image:
                bbox = segmentation_bbox(item["annotation"]["segmentation"], image)
            items.append({
                "key": str(item.get("question_id", idx)),
                "image_path": image_path,
                "bboxes": [bbox],
                "question": region_caption_question(bench, item, region_prompt, class_prompt),
                "raw": item,
            })
    elif bench == "mdvp":
        with open(anno_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        for idx, item in enumerate(data):
            if limit is not None and len(items) >= limit:
                return items
            image_path = resolve_image_path(item["image_path"], image_folder, bench)
            items.append({
                "key": str(idx),
                "image_path": image_path,
                "bboxes": [rle_bbox(item["mask_rle"])],
                "question": region_caption_question(bench, item, region_prompt, class_prompt),
                "raw": item,
            })
    elif bench in {"paco", "lvis"}:
        with open(anno_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            items = load_per_image_region_items(bench, anno_file, image_folder, region_prompt, class_prompt, limit)
            for item in items:
                with Image.open(item["image_path"]) as image:
                    ann = item["raw"]["annotation"]
                    bbox = ann.get("bbox")
                    item["bboxes"] = [coco_xywh_to_xyxy(bbox, image)] if bbox else [segmentation_bbox(ann.get("segmentation"), image)]
        else:
            image_by_id = {img["id"]: img for img in data.get("images", [])}
            category_by_id = {cat["id"]: cat for cat in data.get("categories", [])}
            for idx, ann in enumerate(data.get("annotations", [])):
                if limit is not None and len(items) >= limit:
                    return items
                image_info = image_by_id.get(ann.get("image_id"), {})
                file_name = image_info.get("file_name") or ann.get("file_name") or ann.get("image") or ann.get("image_path")
                image_path = resolve_image_path(file_name, image_folder, bench)
                category = category_by_id.get(ann.get("category_id"), {})
                raw = {"annotation": ann, "image": image_info, "category": category, "category_name": category.get("name")}
                with Image.open(image_path) as image:
                    bbox = ann.get("bbox")
                    xyxy = coco_xywh_to_xyxy(bbox, image) if bbox else segmentation_bbox(ann.get("segmentation"), image)
                items.append({
                    "key": str(ann.get("id", idx)),
                    "image_path": image_path,
                    "bboxes": [xyxy],
                    "question": region_caption_question(bench, raw, region_prompt, class_prompt),
                    "raw": raw,
                })
    if limit is not None:
        items = items[:limit]
    return items


def referenced_prompts(question: str, n_masks: int) -> List[int]:
    refs = sorted({int(x) for x in re.findall(r"<Prompt(\d+)>", question)})
    return refs or list(range(n_masks))


def inject_first_prompt_bboxes(question: str, region_refs: Dict[int, str]) -> str:
    for idx in sorted(region_refs):
        question = re.sub(rf"<Prompt{idx}>", region_refs[idx], question, count=1)
    return question


def content_for_item(args: argparse.Namespace, bench: str, item: Dict[str, Any]) -> List[Dict[str, Any]]:
    aligned_crop = getattr(args, "bbox_crop_prompt", "legacy") == "original_crop"
    if args.region_mode == "bbox_crop" and bench != "dlc" and not aligned_crop:
        raise ValueError("Legacy bbox_crop supports DLC only")
    image = Image.open(item["image_path"]).convert("RGB")
    bboxes = item["bboxes"]

    if args.region_mode == "bbox_crop" and aligned_crop:
        if bench in REGION_CAPTION_BENCHES:
            refs = [0]
            question = "Provide a detailed description of the region <Prompt0>."
            if (bench != "dlc" and getattr(args, "region_prompt", "gar") == "question") or (
                bench in {"paco", "lvis"} and getattr(args, "class_prompt", "describe") == "osprey"
            ):
                question = item["question"]
        else:
            question = item["question"]
            refs = referenced_prompts(question, len(bboxes))
        if not refs or any(idx >= len(bboxes) for idx in refs):
            raise ValueError(f"Invalid region references for {bench}: {refs}")
        region_refs = {idx: format_region_ref(idx, bboxes[idx], image, args.bbox_format) for idx in refs}
        question = inject_first_prompt_bboxes(question, region_refs)
        parts = [{"type": "text", "text": "Original image:\n"}, image_part(image, args)]
        for n, idx in enumerate(refs):
            text = ("\n" + question + "\n") if n == 0 else "\n"
            text += f"Crop of <Prompt{idx}> from the original image:\n"
            parts.extend([{"type": "text", "text": text}, image_part(crop_region(image, bboxes[idx]), args)])
        return parts

    if bench in ("dlc", "paradlc"):
        if args.region_mode == "bbox":
            region_ref = format_region_ref(0, bboxes[0], image, args.bbox_format)
            prompt = f"Describe {region_ref} in detail."
            return [image_part(image, args), text_part(prompt)]
        crop = crop_region(image, bboxes[0])
        if args.region_mode == "bbox_crop":
            region_ref = format_region_ref(0, bboxes[0], image, args.bbox_format)
            prompt = (
                f"The first image is the full scene; the second image is a crop of "
                f"{region_ref} in the first image. Describe {region_ref} in detail."
            )
            return [image_part(image, args), image_part(crop, args), text_part(prompt)]
        return [image_part(image, args), image_part(crop, args), text_part(crop_region_prompt())]

    question = item["question"]
    refs = [idx for idx in referenced_prompts(question, len(bboxes)) if idx < len(bboxes)]
    if args.region_mode == "bbox":
        region_refs = {idx: format_region_ref(idx, bboxes[idx], image, args.bbox_format) for idx in refs}
        return [image_part(image, args), text_part(inject_first_prompt_bboxes(question, region_refs))]

    parts: List[Dict[str, Any]] = [image_part(image, args)]
    for idx in refs:
        parts.append(image_part(crop_region(image, bboxes[idx]), args))
    if len(refs) == 1:
        parts.append(text_part(crop_region_prompt()))
    else:
        parts.append(text_part(crop_relation_prompt()))
    return parts


def extract_letter(text: str) -> str:
    if not text or text.lstrip().lower().startswith('error:'):
        return ''
    match = re.search(r"\b([A-D])\b", text.strip().upper())
    return match.group(0) if match else ""


def report_vqa_accuracy(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {}
    types = sorted({x.get("type", "overall") for x in records})
    for category in types:
        rows = [x for x in records if x.get("type") == category]
        correct = sum(1 for x in rows if extract_letter(x["model_output"]) == str(x["answer"]).strip().upper())
        total = len(rows)
        summary[category] = {"correct": correct, "total": total, "acc": round(correct / total * 100, 1) if total else 0.0}
        print(f"{category}: [{correct}/{total}]={summary[category]['acc']}")
    total = len(records)
    correct = sum(1 for x in records if extract_letter(x["model_output"]) == str(x["answer"]).strip().upper())
    summary["overall"] = {"correct": correct, "total": total, "acc": round(correct / total * 100, 1) if total else 0.0}
    print(f"=> overall: [{correct}/{total}]={summary['overall']['acc']}")
    return summary


def run_one_bench(args: argparse.Namespace, bench: str, output_path: Path, llm, sampling) -> None:
    def_anno, def_imgs, def_max_new = BENCH_DEFAULTS[bench]
    anno_file = args.anno_file or def_anno
    image_folder = args.image_folder or def_imgs
    items = load_items(bench, anno_file, image_folder, args.limit, args.region_prompt, args.class_prompt)
    print(f"Bench      : {bench}")
    print(f"Items      : {len(items)}")
    print(f"Mode       : {args.region_mode}")
    print(f"Output     : {output_path}")

    if bench in ("dlc", "paradlc"):
        results: Dict[str, str] = load_json(output_path, {}) if args.resume else {}
        pending = [item for item in items if item["key"] not in results]
        done = 0
        for start in tqdm(range(0, len(pending), args.batch_size), desc=bench):
            chunk = pending[start:start + args.batch_size]
            batch = [content_for_item(args, bench, item) for item in chunk]
            captions = infer_batch(llm, sampling, batch, args.backend)
            for item, caption in zip(chunk, captions):
                results[item["key"]] = caption
            done += len(chunk)
            if done % args.save_every < args.batch_size:
                save_json(output_path, results)
        save_json(output_path, results)
        print(f"Saved {len(results)} outputs to {output_path}")
        return

    records: List[Dict[str, Any]] = load_json(output_path, []) if args.resume else []
    done_keys = {str(rec.get("_bench_key", idx)) for idx, rec in enumerate(records)}
    pending = [item for item in items if item["key"] not in done_keys]
    done = 0
    for start in tqdm(range(0, len(pending), args.batch_size), desc=bench):
        chunk = pending[start:start + args.batch_size]
        batch = [content_for_item(args, bench, item) for item in chunk]
        captions = infer_batch(llm, sampling, batch, args.backend)
        if len(captions) != len(chunk) or any(not caption.strip() for caption in captions):
            raise RuntimeError('Inference returned missing or empty captions; check the preceding error')
        for item, caption, content in zip(chunk, captions, batch):
            rec = dict(item["raw"])
            rec["model_output"] = caption
            rec["_bench_key"] = item["key"]
            rec["instruction"] = next((p["text"] for p in content if p["type"] == "text"), None)
            if args.region_mode == "bbox_crop" and getattr(args, "bbox_crop_prompt", "legacy") == "original_crop":
                rec["instruction"] = "".join(p["text"] if p["type"] == "text" else "<image>" for p in content)
            records.append(rec)
        done += len(chunk)
        if done % args.save_every < args.batch_size:
            save_json(output_path, records)
    save_json(output_path, records)
    print(f"Saved {len(records)} outputs to {output_path}")
    if bench == "gar_vqa":
        acc_path = output_path.with_name(output_path.stem + "_acc.json")
        save_json(acc_path, report_vqa_accuracy(records))
        print(f"Saved accuracy summary to {acc_path}")


def main() -> int:
    args = parse_args()
    benches = expand_benches(args.bench)
    if args.anno_file and len(benches) > 1:
        raise ValueError("--anno-file can only be used when a single resolved bench is run.")
    if args.image_folder and len(benches) > 1:
        raise ValueError("--image-folder can only be used when a single resolved bench is run.")
    if not args.model_path.is_dir():
        from huggingface_hub import snapshot_download
        args.model_path = Path(snapshot_download(str(args.model_path)))

    model_name = args.model_name or args.model_path.name
    max_new_tokens = args.max_new_tokens or max(BENCH_DEFAULTS[bench][2] for bench in benches)
    print(f"Model      : {args.model_path}")
    print(f"Model name : {model_name}")
    print(f"Benches    : {' '.join(benches)}")
    print(f"Region mode: {args.region_mode}")
    print(f"Backend    : {args.backend}")
    print(f"Empty think: {'keep' if args.keep_empty_think else 'strip'}")
    print("Single GPU : tensor_parallel_size=1")
    if args.limit is not None:
        print(f"LIMIT      : {args.limit}")

    llm, sampling = build_engine(args, max_new_tokens)
    for bench in benches:
        output_path = resolve_output_path(args.output, model_name, bench, len(benches), args.region_mode)
        run_one_bench(args, bench, output_path, llm, sampling)
    print("All requested benches finished.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
