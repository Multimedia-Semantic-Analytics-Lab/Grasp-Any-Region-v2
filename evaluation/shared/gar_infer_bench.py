#!/usr/bin/env python3
"""Unified GAR-Qwen3.5 inference over region caption/QA benchmarks.

Model loading and mask/RoI replay come from the exported HF package; only the
data flow differs per resolved bench:

  dlc          -> DLC-Bench (COCO, single mask/ann, fixed prompt)
                  output: {ann_id: caption}
  paradlc      -> ParaDLC-Bench (image with multiple regions, sequential)
                  output: {image_id_index: caption}
  gar_vqa      -> GAR-Bench-VQA (multiple masks, multiple-choice question)
                  output: list[item + model_output] + exact-match accuracy
  gar_simple   -> GAR-Bench-Caption-Simple (multiple masks, free question)
                  output: list[item + model_output]
  gar_detailed -> GAR-Bench-Caption-Detailed (multiple masks, fixed template)
                  output: list[item + model_output]
  ferret       -> Ferret-Bench region captions
                  output: list[item + model_output + caption]
  mdvp         -> MDVP-Bench region captions
                  output: list[item + model_output + caption]

The model can only address ``prompt_numbers`` regions (<Prompt0..N-1>); mask /
prompt indices >= prompt_numbers are skipped, mirroring the training-side
plugin/dataset.py::_parse_with_explicit_prompts behaviour.

Example:
    python evaluation/shared/gar_infer_bench.py --bench gar \
        --checkpoint <exported-model-dir-or-hf-repo> \
        --output ./output/qwen35_gar_2b
"""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from pycocotools.coco import COCO
from pycocotools import mask as mask_utils
from tqdm import tqdm

EVAL_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = EVAL_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DTYPE_MAP = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
}

BENCHMARK_ROOT = EVAL_ROOT.parent / "data" / "benchmarks"
DLC_ROOT = BENCHMARK_ROOT / "DLCBench"
PARADLC_ROOT = BENCHMARK_ROOT / "ParaDLC-Bench"
GARBENCH_ANN = BENCHMARK_ROOT / "GAR-Bench" / "annotations"
FERRET_ROOT = BENCHMARK_ROOT / "Ferret-Bench"
MDVP_ROOT = BENCHMARK_ROOT / "MDVP-Bench"
PACO_ROOT = BENCHMARK_ROOT / "PACO"
LVIS_ROOT = BENCHMARK_ROOT / "LVIS"
TEST_DATA_ROOT = EVAL_ROOT.parent / "test_data"
COCO_ROOT = Path(os.environ.get("COCO_ROOT", "data/coco"))
COCO_TRAIN2017_ROOT = COCO_ROOT / "train2017"
COCO_VAL2017_ROOT = COCO_ROOT / "val2017"

# Per-bench defaults: (anno_file, image_folder, max_new_tokens)
BENCH_DEFAULTS = {
    "dlc": (
        str(DLC_ROOT / "annotations.json"),
        str(DLC_ROOT),
        256,
    ),
    "paradlc": (
        str(PARADLC_ROOT / "annotations" / "annotations.json"),
        str(PARADLC_ROOT / "annotations" / "images"),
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
DICT_OUTPUT_BENCHES = {"dlc", "paradlc"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run GAR-Qwen3.5 inference on DLC-Bench / GAR-Bench."
    )
    parser.add_argument(
        "--bench",
        required=True,
        nargs="+",
        choices=("dlc", "paradlc", "ferret", "mdvp", "paco", "lvis", "gar", *GAR_BENCHES),
        help="Benchmark(s) to run. 'gar' expands to gar_vqa, gar_simple and gar_detailed.",
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Self-contained exported GAR model directory or Hugging Face repo ID.",
    )
    parser.add_argument("--model_path", default=None, help="Deprecated: export raw checkpoints first; do not pass a base model at inference.")
    parser.add_argument("--anno_file", default=None, help="Override annotation file (defaults per --bench).")
    parser.add_argument("--image_folder", default=None, help="Override image folder (defaults per --bench).")
    parser.add_argument("--output", default=None, help="Override output path (defaults per --bench under ./output).")
    parser.add_argument("--dtype", choices=sorted(DTYPE_MAP), default="bf16")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--prompt_index", type=int, default=0, help="Prompt slot for the single-region (dlc) case.")
    parser.add_argument("--prompt_numbers", type=int, default=5)
    parser.add_argument("--roi_output_size", type=int, default=16)
    parser.add_argument("--max_new_tokens", type=int, default=None, help="Defaults per --bench.")
    parser.add_argument("--region-prompt", choices=("gar", "question"), default="gar",
                        help="ferret/mdvp instruction: fixed GAR describe prompt or the bench question.")
    parser.add_argument("--class-prompt", choices=("osprey", "describe"), default="describe",
                        help="paco/lvis instruction: detailed caption (training-aligned; category is "
                             "extracted at judge time) or Osprey's short category question.")
    parser.add_argument("--save-every", type=int, default=20, help="Save partial outputs every N new records.")
    parser.add_argument("--model_name", default=None, help="Used for the default output filename.")
    parser.add_argument("--limit", type=int, default=None, help="Optional number of items for smoke tests.")
    parser.add_argument("--resume", action="store_true", help="Reuse existing output and skip completed items.")
    parser.add_argument("--shard", type=str, default=None,
                        help="Run a single shard IDX/NUM, e.g. 0/8.")
    parser.add_argument("--num-gpus", type=int, default=0,
                        help="Auto-shard across this many GPUs when --shard is omitted.")
    parser.add_argument("--merge", action="store_true",
                        help="Merge shard output files into final bench output, then exit.")
    parser.add_argument("--keep-shards", action="store_true",
                        help="Keep shard files after a successful merge.")
    parser.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args()


def expand_benches(bench_groups: List[str]) -> List[str]:
    benches: List[str] = []
    for group in bench_groups:
        if group in REGION_CAPTION_BENCHES or group in GAR_BENCHES:
            benches.append(group)
        elif group == "gar":
            benches.extend(GAR_BENCHES)
        else:
            raise NotImplementedError(group)

    deduped: List[str] = []
    seen = set()
    for bench in benches:
        if bench in seen:
            continue
        deduped.append(bench)
        seen.add(bench)
    return deduped


def expand_bench_groups(bench_groups: List[str]) -> List[str]:
    """Backward-compatible alias for older imports."""
    return expand_benches(bench_groups)


def resolve_image_path(path_or_name: str, image_folder: str, bench: str) -> str:
    p = Path(path_or_name)
    if p.is_absolute() and p.exists():
        return str(p)

    folder = Path(image_folder)
    candidates = []
    if p.is_absolute():
        candidates.append(folder / p.name)
        # MDVP annotations were copied from another absolute root; keep the
        # subtree below "data/" and remap it into the local benchmark mirror.
        parts = p.parts
        if "data" in parts:
            rel = Path(*parts[parts.index("data") + 1:])
            candidates.append(folder / "data" / rel)
            candidates.append(folder / rel)
    else:
        if bench in {"paco", "lvis"}:
            # These files use bare COCO names. PACO samples are mostly train2017
            # while LVIS validation samples are mostly val2017, so the split
            # order must be bench-aware and include sibling split directories.
            split_order = ["val2017", "train2017", "unlabeled2017"] if bench == "lvis" else ["train2017", "val2017", "unlabeled2017"]
            candidates.append(folder / p)
            if folder.name in {"train2017", "val2017", "unlabeled2017"}:
                candidates.extend(folder.parent / split / p for split in split_order)
            else:
                candidates.extend(folder / split / p for split in split_order)
            candidates.append(folder / "coco" / "val2017" / p)
            candidates.append(folder / "coco" / "train2017" / p)
        else:
            candidates.append(folder / p)
            candidates.append(folder / "images" / p)
            candidates.append(folder / "val2017" / p)
            candidates.append(folder / "train2017" / p)
            candidates.append(folder / "coco" / "val2017" / p)
            candidates.append(folder / "coco" / "train2017" / p)
        candidates.append(folder / "annotations" / "images" / p)
        if bench == "ferret":
            candidates.append(FERRET_ROOT / "annotations" / "coco" / "val2017" / p)
        if bench == "paradlc":
            candidates.append(PARADLC_ROOT / "annotations" / "images" / p)

    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return str(candidates[0] if candidates else p)


def resolve_gar_image_path(item: Dict[str, Any], image_folder: str, bench: str, idx: int) -> str:
    image_value = item.get("image_path") or item.get("image")
    for candidate in (item.get("image_path"), item.get("image")):
        if candidate is None:
            continue
        image_value = candidate
        resolved = Path(resolve_image_path(image_value, image_folder, bench))
        if resolved.exists():
            return str(resolved)

    prefix = {
        "gar_vqa": "vqa",
        "gar_simple": "caption_simple",
        "gar_detailed": "caption_detailed",
    }.get(bench)
    if prefix:
        local = Path(image_folder) / "images" / f"{prefix}_{idx}.png"
        if local.exists():
            return str(local)
        local = Path(image_folder) / f"{prefix}_{idx}.png"
        if local.exists():
            return str(local)

    return str(Path(image_folder) / Path(str(image_value)).name)


def clean_generation_text(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"</?think>", "", text, flags=re.IGNORECASE)
    return text.strip()


def decode_region_generation(tokenizer, token_ids) -> str:
    # Older checkpoints mark semantic region references as special tokens.
    # Preserve those references (and think delimiters for the cleanup below).
    retained = {tokenizer.convert_tokens_to_ids(token) for token in tokenizer.all_special_tokens
                if re.fullmatch(r"<Prompt\d+>|</?think>", token)}
    removed = set(tokenizer.all_special_ids) - retained
    ids = token_ids.tolist() if hasattr(token_ids, "tolist") else token_ids
    return tokenizer.decode([token for token in ids if token not in removed], skip_special_tokens=False)


def polygon_to_mask(segmentation: Any, height: int, width: int) -> np.ndarray:
    if isinstance(segmentation, dict):
        return _decode_rle(segmentation)
    rles = mask_utils.frPyObjects(segmentation, height, width)
    return mask_utils.decode(mask_utils.merge(rles)).astype(np.uint8)


def bbox_to_mask(bbox: List[float], height: int, width: int) -> np.ndarray:
    x, y, w, h = [float(v) for v in bbox[:4]]
    x0 = max(0, min(width, int(np.floor(x))))
    y0 = max(0, min(height, int(np.floor(y))))
    x1 = max(0, min(width, int(np.ceil(x + w))))
    y1 = max(0, min(height, int(np.ceil(y + h))))
    mask = np.zeros((height, width), dtype=np.uint8)
    if x1 > x0 and y1 > y0:
        mask[y0:y1, x0:x1] = 1
    return mask


def build_region_caption_question(prompt_index: int, roi_token_count: int, instruction: str) -> str:
    prompt_token = f"<Prompt{prompt_index}>"
    object_token = f"<Object{prompt_index}>"
    return (
        f"There are some objects I am curious about: {prompt_token};\n"
        f"{prompt_token}: {object_token * roi_token_count}"
        f"{instruction}"
    )


REGION_DESCRIBE_INSTRUCTION = "Describe this masked region in detail."
# Osprey lvis_paco_eval.py protocol ("What is the category of <region>? Using
# only one word or phrase."), phrased with the "masked region" wording of the
# GAR training prompts.
REGION_CLASS_INSTRUCTION = "What is the category of the masked region? Using only one word or phrase."


def region_caption_instruction(
    bench: str,
    item: Dict[str, Any],
    region_prompt: str = "gar",
    class_prompt: str = "describe",
) -> str:
    """``region_prompt`` (ferret/mdvp): ``gar`` = fixed describe prompt used by the
    official GAR Ferret/MDVP scripts; ``question`` = the bench's own question.
    ``class_prompt`` (paco/lvis): ``osprey`` = short category answer scored by
    SS / sIoU; ``describe`` = detailed region caption."""
    if bench == "ferret" and region_prompt == "question":
        text = str(item.get("text") or "").replace("<region>", "the masked region")
        if text:
            return text
    if bench == "mdvp" and region_prompt == "question":
        question = str(item.get("question") or "").strip()
        if question:
            return question
    if bench in {"paco", "lvis"} and class_prompt == "osprey":
        return REGION_CLASS_INSTRUCTION
    return REGION_DESCRIBE_INSTRUCTION


def load_coco_style_region_items(
    bench: str,
    anno_file: str,
    image_folder: str,
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    with open(anno_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or "annotations" not in data:
        raise ValueError(f"{bench} expects a COCO/LVIS/PACO-style JSON with an annotations field: {anno_file}")

    image_by_id = {img["id"]: img for img in data.get("images", [])}
    category_by_id = {cat["id"]: cat for cat in data.get("categories", [])}
    items: List[Dict[str, Any]] = []
    for idx, ann in enumerate(data.get("annotations", [])):
        if limit is not None and len(items) >= limit:
            return items
        image_info = image_by_id.get(ann.get("image_id"), {})
        file_name = (
            image_info.get("file_name")
            or ann.get("file_name")
            or ann.get("image")
            or ann.get("image_path")
        )
        if not file_name:
            raise KeyError(f"{bench} annotation lacks resolvable image file at index {idx}")
        category = category_by_id.get(ann.get("category_id"), {})
        raw = {
            "annotation": ann,
            "image": image_info,
            "category": category,
            "category_name": category.get("name"),
        }
        items.append({
            "key": str(ann.get("id", idx)),
            "image_path": resolve_image_path(file_name, image_folder, bench),
            "_segmentation": ann.get("segmentation"),
            "_bbox": ann.get("bbox"),
            "_height": image_info.get("height"),
            "_width": image_info.get("width"),
            "question": None,
            "raw": raw,
        })
    return items


def load_per_image_region_items(
    bench: str,
    anno_file: str,
    image_folder: str,
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Load MDVP-PACO/LVIS style files: one image row with many region anns."""
    with open(anno_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"{bench} per-image region format expects a JSON list: {anno_file}")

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
                "_segmentation": ann.get("segmentation"),
                "_bbox": ann.get("bbox"),
                "_height": image_item.get("height"),
                "_width": image_item.get("width"),
                "question": None,
                "raw": raw,
            })
    return items


def load_items(bench: str, anno_file: str, image_folder: str, limit: Optional[int]):
    items: List[Dict[str, Any]] = []
    if bench == "dlc":
        coco = COCO(anno_file)
        ann_ids = list(coco.anns.keys())
        for ann_id in ann_ids:
            if limit is not None and len(items) >= limit:
                return items
            ann = coco.anns[ann_id]
            img_info = coco.loadImgs([ann["image_id"]])[0]
            image_path = Path(image_folder) / "images" / img_info["file_name"]
            if not image_path.exists():
                image_path = Path(image_folder) / img_info["file_name"]
            items.append({
                "key": str(ann_id),
                "image_path": str(image_path),
                "_coco_ann": ann,
                "_coco": coco,
                "question": None,  # built later (needs roi_token_count)
                "raw": None,
            })
    elif bench == "paradlc":
        with open(anno_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        for image_item in data:
            if limit is not None and len(items) >= limit:
                return items
            image_path = resolve_image_path(image_item["file_name"], image_folder, bench)
            for ann in image_item.get("annotations", []):
                if limit is not None and len(items) >= limit:
                    return items
                key = f"{image_item['image_id']}_{ann['index']}"
                items.append({
                    "key": key,
                    "image_path": image_path,
                    "_mask_rles": [ann["mask_rle"]],
                    "question": None,
                    "raw": {"image": image_item, "annotation": ann},
                })
    elif bench == "ferret":
        with open(anno_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        for idx, it in enumerate(data):
            if limit is not None and len(items) >= limit:
                return items
            image_path = resolve_image_path(it["image"], image_folder, bench)
            items.append({
                "key": str(it.get("question_id", idx)),
                "image_path": image_path,
                "_segmentation": it["annotation"]["segmentation"],
                "question": None,
                "raw": it,
            })
    elif bench == "mdvp":
        with open(anno_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        for idx, it in enumerate(data):
            if limit is not None and len(items) >= limit:
                return items
            image_path = resolve_image_path(it["image_path"], image_folder, bench)
            items.append({
                "key": str(idx),
                "image_path": image_path,
                "_mask_rles": [it["mask_rle"]],
                "question": None,
                "raw": it,
            })
    elif bench in {"paco", "lvis"}:
        with open(anno_file, "r", encoding="utf-8") as f:
            root = json.load(f)
        if isinstance(root, dict):
            # Re-read inside the helper to keep the branch implementations simple.
            items.extend(load_coco_style_region_items(bench, anno_file, image_folder, limit))
        elif isinstance(root, list):
            items.extend(load_per_image_region_items(bench, anno_file, image_folder, limit))
        else:
            raise ValueError(f"Unsupported {bench} annotation root type: {type(root).__name__}")
    else:
        with open(anno_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        for idx, it in enumerate(data):
            if limit is not None and len(items) >= limit:
                return items
            mask_field = it.get("mask_rles") or it.get("mask_rle") or []
            if isinstance(mask_field, dict):
                mask_field = [mask_field]
            if (it.get("image_path") or it.get("image")) is None:
                raise KeyError(f"{bench} item has neither image_path nor image: {it.keys()}")
            image_path = resolve_gar_image_path(it, image_folder, bench, idx)
            items.append({
                "key": str(idx),
                "image_path": image_path,
                "_mask_rles": mask_field,
                "question": build_gar_question(bench, it),
                "raw": it,
            })
    if limit is not None:
        items = items[:limit]
    return items


def item_masks(bench: str, item: Dict[str, Any], image: Optional[Image.Image] = None) -> List[np.ndarray]:
    if bench == "dlc":
        return [item["_coco"].annToMask(item["_coco_ann"])]
    if bench == "ferret":
        if image is None:
            raise ValueError("ferret polygon masks need image size")
        return [polygon_to_mask(item["_segmentation"], image.height, image.width)]
    if bench in {"paco", "lvis"}:
        if image is None:
            raise ValueError(f"{bench} masks need image size")
        segmentation = item.get("_segmentation")
        if segmentation:
            try:
                return [polygon_to_mask(segmentation, image.height, image.width)]
            except Exception:
                bbox = item.get("_bbox")
                if bbox:
                    return [bbox_to_mask(bbox, image.height, image.width)]
                raise
        bbox = item.get("_bbox")
        if bbox:
            return [bbox_to_mask(bbox, image.height, image.width)]
        raise ValueError(f"{bench} item has neither segmentation nor bbox")
    return [_decode_rle(rle) for rle in item["_mask_rles"]]


def legacy_expand_benches(bench_groups: List[str]) -> List[str]:
    """Deprecated alias kept for external callers that imported this name."""
    benches: List[str] = []
    for group in bench_groups:
        if group == "dlc":
            benches.append("dlc")
        elif group == "gar":
            benches.extend(GAR_BENCHES)
        else:
            raise NotImplementedError(group)

    deduped: List[str] = []
    seen = set()
    for bench in benches:
        if bench in seen:
            continue
        deduped.append(bench)
        seen.add(bench)
    return deduped


def resolve_output_path(
    output: Optional[str],
    model_name: str,
    bench: str,
    total_benches: int,
) -> Path:
    if output is None:
        return EVAL_ROOT / "output" / "region" / f"{model_name}_{bench}.json"

    output_path = Path(output)
    if output_path.suffix and total_benches == 1:
        return output_path
    if output_path.suffix:
        return output_path.with_name(f"{output_path.stem}_{bench}{output_path.suffix}")
    return output_path / f"{bench}.json"


def shard_output_path(path: Path, shard_idx: int, shard_num: int) -> Path:
    if shard_num <= 1:
        return path
    return path.with_name(f"{path.stem}.shard{shard_idx}-of-{shard_num}{path.suffix}")


def default_model_name_from_checkpoint(checkpoint: Path) -> str:
    if checkpoint.name.startswith("checkpoint-") and checkpoint.parent.parent != checkpoint.parent:
        return checkpoint.parent.parent.name
    return checkpoint.name


def shard_list(items: List[Dict[str, Any]], shard: Tuple[int, int]) -> List[Dict[str, Any]]:
    idx, num = shard
    if num <= 1:
        return items
    return [x for i, x in enumerate(items) if i % num == idx]


def detect_gpu_count() -> int:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and visible.strip():
        return max(len([x for x in visible.split(",") if x.strip()]), 1)
    try:
        count = torch.cuda.device_count()
    except Exception:
        count = 0
    return max(count, 1)


# ---------------------------------------------------------------------------
# Data loading: normalise each bench into a list of Items.
#   image_path: str
#   masks:      list[np.uint8 (H,W)]  -- region i corresponds to <Prompt_i>
#   question:   str                   -- already references <Prompt_i> where relevant
#   key:        str                   -- unique id
#   raw:        original json item (for list output)
# ---------------------------------------------------------------------------
def _decode_rle(rle: Dict[str, Any]) -> np.ndarray:
    return mask_utils.decode(rle).astype(np.uint8)


def build_dlc_question(prompt_index: int, roi_token_count: int) -> str:
    return build_region_caption_question(
        prompt_index, roi_token_count, "Describe this masked region in detail."
    )


def build_gar_question(bench: str, item: Dict[str, Any]) -> str:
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


def load_dict_outputs(path: Path) -> Dict[str, str]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return {str(k): v for k, v in json.load(f).items()}


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=4, ensure_ascii=False)
    tmp.replace(path)


def extract_letter(text: str) -> str:
    if not text or text.lstrip().lower().startswith('error:'):
        return ''
    m = re.search(r"\b([A-D])\b", text.strip().upper())
    return m.group(0) if m else ""


def report_vqa_accuracy(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {}
    types = sorted({x.get("type", "overall") for x in records})
    for category in types:
        rows = [x for x in records if x.get("type") == category]
        total = len(rows)
        correct = sum(1 for x in rows if extract_letter(x["model_output"]) == str(x["answer"]).strip().upper())
        acc = round(correct / total * 100, 1) if total else 0.0
        summary[category] = {"correct": correct, "total": total, "acc": acc}
        print(f"{category}: [{correct}/{total}]={acc}")
    total = len(records)
    correct = sum(1 for x in records if extract_letter(x["model_output"]) == str(x["answer"]).strip().upper())
    acc = round(correct / total * 100, 1) if total else 0.0
    summary["overall"] = {"correct": correct, "total": total, "acc": acc}
    print(f"=> overall: [{correct}/{total}]={acc}")
    return summary


def merge_outputs_for_benches(args, model_name: str, benches: List[str], keep_shards: bool) -> None:
    import glob

    for bench in benches:
        final_path = resolve_output_path(args.output, model_name, bench, len(benches))
        parts = sorted(glob.glob(str(final_path.with_name(f"{final_path.stem}.shard*-of-*{final_path.suffix}"))))
        if not parts:
            print(f"[merge] {bench}: no shard files for {final_path}")
            continue

        if bench in DICT_OUTPUT_BENCHES:
            merged: Dict[str, str] = {}
            for p in parts:
                with open(p, "r", encoding="utf-8") as f:
                    merged.update({str(k): v for k, v in json.load(f).items()})
            save_json(final_path, merged)
            print(f"[merge] {bench}: {len(parts)} shards -> {final_path} ({len(merged)} items)")
        else:
            merged_list: List[Dict[str, Any]] = []
            for p in parts:
                with open(p, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, list):
                    merged_list.extend(data)
            save_json(final_path, merged_list)
            print(f"[merge] {bench}: {len(parts)} shards -> {final_path} ({len(merged_list)} items)")
            if bench == "gar_vqa":
                save_json(final_path.with_name(final_path.stem + "_acc.json"), report_vqa_accuracy(merged_list))

        if not keep_shards:
            for p in parts:
                Path(p).unlink()
            print(f"[merge] {bench}: removed {len(parts)} shard files")


def orchestrate(args, model_name: str, benches: List[str], num_gpus: int) -> int:
    base_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if base_visible is not None and base_visible.strip():
        gpu_ids = [d.strip() for d in base_visible.split(",") if d.strip()]
    else:
        gpu_ids = [str(i) for i in range(num_gpus)]
    gpu_ids = gpu_ids[:num_gpus]
    num_gpus = len(gpu_ids)
    print(f"[orchestrate] launching {num_gpus} worker(s) on GPU(s): {','.join(gpu_ids)}")

    common = [
        sys.executable, str(Path(__file__).resolve()),
        "--checkpoint", str(args.checkpoint),
        "--dtype", args.dtype,
        "--device", "cuda:0",
        "--prompt_index", str(args.prompt_index),
        "--prompt_numbers", str(args.prompt_numbers),
        "--roi_output_size", str(args.roi_output_size),
        "--model_name", model_name,
        "--resume",
        "--_worker",
    ]
    if args.model_path:
        common += ["--model_path", args.model_path]
    if args.anno_file:
        common += ["--anno_file", args.anno_file]
    if args.image_folder:
        common += ["--image_folder", args.image_folder]
    if args.output:
        common += ["--output", args.output]
    if args.limit is not None:
        common += ["--limit", str(args.limit)]
    if args.max_new_tokens is not None:
        common += ["--max_new_tokens", str(args.max_new_tokens)]
    common += ["--save-every", str(args.save_every)]
    common += ["--region-prompt", args.region_prompt, "--class-prompt", args.class_prompt]
    common += ["--bench", *args.bench]

    procs = []
    for shard_idx, gpu in enumerate(gpu_ids):
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = gpu
        cmd = common + ["--shard", f"{shard_idx}/{num_gpus}"]
        print(f"[orchestrate] worker {shard_idx} -> GPU {gpu}")
        procs.append(subprocess.Popen(cmd, env=env))

    failed = 0
    for shard_idx, proc in enumerate(procs):
        ret = proc.wait()
        if ret != 0:
            failed += 1
            print(f"[orchestrate] worker {shard_idx} FAILED (exit {ret})")
    if failed:
        print(f"[orchestrate] {failed}/{num_gpus} worker(s) failed; NOT merging/cleaning up.")
        return 1

    print("[orchestrate] all workers finished; merging shards ...")
    merge_outputs_for_benches(args, model_name, benches, args.keep_shards)
    print("[orchestrate] done.")
    return 0


def run_one_bench(
    args,
    bench: str,
    output_path: Path,
    *,
    hf,
    roi_token_count: int,
) -> None:
    def_anno, def_imgs, def_max_new = BENCH_DEFAULTS[bench]
    anno_file = args.anno_file or def_anno
    image_folder = args.image_folder or def_imgs
    max_new_tokens = args.max_new_tokens if args.max_new_tokens is not None else def_max_new
    if args.max_new_tokens is None and bench in {"paco", "lvis"} and args.class_prompt == "osprey":
        max_new_tokens = 128

    items = load_items(bench, anno_file, image_folder, args.limit)
    shard = (0, 1)
    if args.shard:
        shard = tuple(int(x) for x in args.shard.split("/"))
        items = shard_list(items, shard)
    print(f"Bench      : {bench}")
    print(f"Items      : {len(items)}")
    print(f"Output     : {output_path}")
    print(f"Shard      : {shard[0]}/{shard[1]}")

    is_dict_output = bench in DICT_OUTPUT_BENCHES

    # resume state
    dict_outputs: Dict[str, str] = load_dict_outputs(output_path) if (is_dict_output and args.resume) else {}
    list_records: List[Dict[str, Any]] = []
    done_keys = set()
    if not is_dict_output and args.resume and output_path.exists():
        with output_path.open("r", encoding="utf-8") as f:
            prev = json.load(f)
        if isinstance(prev, list):
            list_records = prev
            done_keys = {str(x.get("key", i)) for i, x in enumerate(prev)}

    pbar = tqdm(items, desc=bench.upper())
    for item in pbar:
        key = item["key"]
        if is_dict_output and key in dict_outputs:
            continue
        if not is_dict_output and key in done_keys:
            continue

        instruction = None
        try:
            image = Image.open(item["image_path"]).convert("RGB")
            masks = item_masks(bench, item, image)
            masks = [np.asarray(Image.fromarray(np.asarray(mask, dtype=np.uint8)).resize(
                image.size, Image.Resampling.NEAREST)) if np.asarray(mask).shape != (image.height, image.width)
                else mask for mask in masks]

            if bench in REGION_CAPTION_BENCHES:
                instruction = region_caption_instruction(
                    bench, item.get("raw") or {}, args.region_prompt, args.class_prompt
                )
                question = build_region_caption_question(args.prompt_index, roi_token_count, instruction)
            else:
                question = item["question"]
            text = hf.generate(image, masks, question, max_new_tokens,
                               single_region=bench in REGION_CAPTION_BENCHES)
        except Exception as exc:
            text = f"Error: {type(exc).__name__}: {exc}"
            print(f"[warn] {bench} key={key} skipped: {text}")

        if is_dict_output:
            dict_outputs[key] = text
            if args.save_every > 0 and len(dict_outputs) % args.save_every == 0:
                save_json(output_path, dict_outputs)
        else:
            rec = dict(item["raw"])
            rec["key"] = key
            rec["resolved_image_path"] = item["image_path"]
            rec["model_output"] = text
            if instruction is not None:
                rec["instruction"] = instruction
            if bench in {"ferret", "mdvp"}:
                rec["caption"] = text
            list_records.append(rec)
            if args.save_every > 0 and len(list_records) % args.save_every == 0:
                save_json(output_path, list_records)

    if is_dict_output:
        save_json(output_path, dict_outputs)
        print(f"Saved {len(dict_outputs)} outputs to {output_path}")
    else:
        save_json(output_path, list_records)
        print(f"Saved {len(list_records)} outputs to {output_path}")
        if bench == "gar_vqa":
            summary = report_vqa_accuracy(list_records)
            acc_path = output_path.with_name(output_path.stem + "_acc.json")
            save_json(acc_path, summary)
            print(f"Saved accuracy summary to {acc_path}")

    values = list(dict_outputs.values()) if is_dict_output else [r['model_output'] for r in list_records]
    failures = sum(not value.strip() or value.startswith('Error:') for value in values)
    if failures:
        raise RuntimeError(f'{failures} inference failures; inspect {output_path} before scoring')


def main():
    args = parse_args()
    checkpoint = Path(args.checkpoint)
    if args.model_path:
        raise ValueError("Export with train/sft/gar_v2/export_hf.py first; --model_path is not needed.")
    if args.prompt_index != 0:
        raise ValueError("The packaged runtime uses Prompt0 for single-region captions.")
    benches = expand_benches(args.bench)
    if args.anno_file and len(benches) > 1:
        raise ValueError("--anno_file can only be used when a single resolved bench is run.")

    model_name = args.model_name or default_model_name_from_checkpoint(checkpoint)

    if args.merge:
        merge_outputs_for_benches(args, model_name, benches, args.keep_shards)
        return

    if args.shard is None and not args._worker:
        num_gpus = args.num_gpus if args.num_gpus > 0 else detect_gpu_count()
        if num_gpus > 1:
            raise SystemExit(orchestrate(args, model_name, benches, num_gpus))

    shard_idx, shard_num = (0, 1)
    if args.shard:
        shard_idx, shard_num = (int(x) for x in args.shard.split("/"))

    from inference.hf_inference import GARHF
    hf = GARHF.from_pretrained(args.checkpoint, device=args.device, trust_remote_code=True,
                               image_tokens=int(os.environ.get("IMAGE_MAX_TOKEN_NUM", "4352")))
    roi_token_count = hf.model.roi_output_size ** 2
    if args.prompt_numbers != hf.model.prompt_numbers or args.roi_output_size != hf.model.roi_output_size:
        raise ValueError('CLI region layout must match the exported checkpoint config')

    print(f"Bench args : {' '.join(args.bench)}")
    print(f"Run benches: {' '.join(benches)}")
    for bench in benches:
        output_path = resolve_output_path(args.output, model_name, bench, len(benches))
        output_path = shard_output_path(output_path, shard_idx, shard_num)
        run_one_bench(
            args, bench, output_path,
            hf=hf,
            roi_token_count=roi_token_count,
        )


if __name__ == "__main__":
    main()
