"""Framework-agnostic helpers for GAR region inputs.

A GAR "region" is identified by its index ``k`` (``0 <= k < num_regions``),
which ties together three things used by the checkpoint:

* ``<Prompt{k}>``  - the id painted into the visual-prompt (mask) image,
* ``<Object{k}>``  - the crop placeholder token (``crop_token_ids[k]``),
* ``bboxes[k]``    - the normalized ``[x1, y1, x2, y2]`` box used by ROI-Align.

Per-image region data accepted by the vLLM plugin (all keys optional)::

    {
        "masks": [mask_0, mask_1, ...],   # or "mask" / "mask_rle" for one region
        "bboxes": {crop_token_id: box} | [box_0, box_1, ...],
        "feature_replay": True,           # False -> no <Object{k}> crops
        "global_mask_values": ...,        # legacy: pre-processed mask patches
    }

A mask can be a ``HxW`` numpy array / torch tensor, a PIL image or a COCO RLE
dict (``{"size": [h, w], "counts": ...}``). ``None`` entries are allowed and
mean "region ``k`` is not used".
"""

from collections.abc import Mapping, Sequence
import json
import re
from typing import Any

import numpy as np
from PIL import Image

GAR_ITEM_KEYS = ("masks", "bboxes", "feature_replay", "global_mask_values", "crop_order", "mask_order")
_ITEM_KEY_ALIASES = {"mask": "masks", "mask_rle": "masks", "boxes": "bboxes"}
_OBJECT_TOKEN_RE = re.compile(r"<Object(\d+)>")


def normalize_region_item(raw: Mapping[str, Any] | None) -> dict[str, Any]:
    """Canonicalize the user-facing region keys of a single image item."""
    if raw is None:
        return {}
    raw = dict(raw)
    # verl compact GAR records: a single RLE denotes Prompt1; multi-region
    # records carry explicit slot ids and use list order for overlap priority.
    mode = raw.pop("gar_mask_mode", None)
    rle = raw.pop("gar_mask_rle", None)
    if mode not in (None, "region_rle"):
        raise ValueError(f"Unsupported compact GAR mask mode: {mode!r}")
    if isinstance(rle, str):
        rle = json.loads(rle) if rle else None
    if rle is not None:
        if "masks" in raw or "mask" in raw or "mask_rle" in raw:
            raise ValueError("Do not combine compact gar_mask_rle and masks")
        regions = rle if isinstance(rle, list) else [{"prompt_id": 1, "rle": rle}]
        masks, order = [], []
        for region in regions:
            idx = int(region["prompt_id"])
            if idx < 0 or idx > 255 or idx in order:
                raise ValueError(f"Invalid or duplicate GAR prompt_id: {idx}")
            masks.extend([None] * max(0, idx + 1 - len(masks)))
            masks[idx] = region["rle"]
            order.append(idx)
        raw["masks"] = masks
        raw["mask_order"] = order
    item: dict[str, Any] = {}
    for key, value in raw.items():
        if key == "image":
            continue
        key = _ITEM_KEY_ALIASES.get(key, key)
        if key not in GAR_ITEM_KEYS:
            raise ValueError(
                f"Unknown GAR region key {key!r}; expected one of "
                f"{sorted(GAR_ITEM_KEYS + tuple(_ITEM_KEY_ALIASES))}."
            )
        if value is None:
            continue
        if key == "masks" and not isinstance(value, (list, tuple)):
            value = [value]
        item[key] = value
    return item


def _decode_rle_counts(counts: list[int], height: int, width: int) -> np.ndarray:
    flat = np.zeros(height * width, dtype=np.uint8)
    index, value = 0, 0
    for count in counts:
        count = int(count)
        if value == 1:
            flat[index:index + count] = 1
        index += count
        value = 1 - value
    if index != height * width:
        raise ValueError(f"RLE length mismatch: got {index}, expected {height * width}")
    return flat.reshape((height, width), order="F")


def _decode_compressed_counts(counts: str) -> list[int]:
    numbers: list[int] = []
    current, shift = 0, 0
    for char in counts:
        value = ord(char) - 48
        current |= (value & 0x1F) << shift
        if value & 0x20:
            shift += 5
            continue
        if value & 0x10:
            current |= -1 << (shift + 5)
        if len(numbers) > 2:
            current += numbers[-2]
        numbers.append(current)
        current, shift = 0, 0
    return numbers


def decode_rle(rle: Mapping[str, Any]) -> np.ndarray:
    height, width = (int(v) for v in rle["size"])
    counts = rle["counts"]
    try:
        from pycocotools import mask as mask_utils

        if isinstance(counts, list):
            rle_obj = mask_utils.frPyObjects(dict(rle), height, width)
        else:
            rle_obj = {
                "size": [height, width],
                "counts": counts.encode("utf-8") if isinstance(counts, str) else counts,
            }
        return np.asarray(mask_utils.decode(rle_obj), dtype=np.uint8)
    except ImportError:
        pass
    if isinstance(counts, (bytes, bytearray)):
        counts = counts.decode("utf-8")
    if isinstance(counts, str):
        counts = _decode_compressed_counts(counts)
    return _decode_rle_counts(counts, height, width)


def decode_mask(mask: Any) -> np.ndarray:
    """Decode any supported mask representation into a ``HxW`` bool array."""
    if isinstance(mask, Mapping):
        arr = decode_rle(mask)
    elif isinstance(mask, Image.Image):
        arr = np.asarray(mask.convert("L"))
    elif hasattr(mask, "detach"):
        arr = mask.detach().cpu().numpy()
    else:
        arr = np.asarray(mask)
    if arr.ndim == 3:
        arr = arr[..., 0] if arr.shape[-1] == 1 else arr.any(axis=-1)
    if arr.ndim != 2:
        raise ValueError(f"Mask must be 2D (HxW), got shape {arr.shape}.")
    return arr.astype(bool)


def resize_mask(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    if mask.shape == (height, width):
        return mask
    resized = Image.fromarray(mask.astype(np.uint8) * 255).resize(
        (width, height), Image.NEAREST
    )
    return np.asarray(resized) > 0


def mask_to_bbox(mask: np.ndarray) -> list[float]:
    """Tight normalized box, matching the GAR training dataset convention."""
    rows = np.flatnonzero(mask.any(axis=1))
    if rows.size == 0:
        raise ValueError("Cannot derive a bbox from an empty mask.")
    cols = np.flatnonzero(mask.any(axis=0))
    height, width = mask.shape
    y_min, y_max = rows[0], rows[-1]
    x_min, x_max = cols[0], cols[-1]
    return [x_min / width, y_min / height, x_max / width, y_max / height]


def build_visual_prompt(
    masks: Sequence[np.ndarray | None],
    width: int,
    height: int,
    no_prompt_id: int,
    mask_order: Sequence[int] | None = None,
) -> np.ndarray:
    """Paint region ``k`` with id ``k``; earlier regions win on overlap."""
    filled = np.full((height, width), no_prompt_id, dtype=np.uint8)
    order = list(range(len(masks))) if mask_order is None else list(mask_order)
    if mask_order is not None and (len(set(order)) != len(order) or set(order) != {i for i, m in enumerate(masks) if m is not None}):
        raise ValueError("mask_order must list each active region exactly once")
    for region_idx in order:
        mask = masks[region_idx]
        if mask is None:
            continue
        area = mask & (filled == no_prompt_id)
        filled[area] = region_idx
    return filled


def resolve_crop_index(key: Any, crop_token_ids: Sequence[int]) -> int:
    if isinstance(key, str):
        match = _OBJECT_TOKEN_RE.fullmatch(key.strip())
        if match:
            idx = int(match.group(1))
            if idx >= len(crop_token_ids):
                raise ValueError(f"{key} exceeds the {len(crop_token_ids)} crop slots.")
            return idx
        key = int(key)
    key = int(key)
    if key in crop_token_ids:
        return list(crop_token_ids).index(key)
    if 0 <= key < len(crop_token_ids):
        return key
    raise ValueError(f"Unknown crop key {key!r}; expected a crop token id or region index.")


def normalize_bboxes(raw: Any, crop_token_ids: Sequence[int]) -> dict[int, list[float]]:
    """Return ``{region_idx: [x1, y1, x2, y2]}`` from a dict or list."""
    if raw is None:
        return {}
    if hasattr(raw, "tolist"):
        raw = raw.tolist()
    if isinstance(raw, Mapping):
        pairs = [(resolve_crop_index(k, crop_token_ids), v) for k, v in raw.items()]
    else:
        pairs = list(enumerate(raw))
    bboxes: dict[int, list[float]] = {}
    for region_idx, box in pairs:
        if box is None:
            continue
        box = [float(v) for v in box]
        if len(box) != 4:
            raise ValueError(f"bbox for region {region_idx} must have 4 values, got {box}.")
        if all(v < 0 for v in box):
            continue
        if region_idx >= len(crop_token_ids):
            raise ValueError(f"Region {region_idx} exceeds the {len(crop_token_ids)} crop slots.")
        x1, y1, x2, y2 = (min(max(v, 0.0), 1.0) for v in box)
        if x2 < x1 or y2 < y1:
            raise ValueError(f"Invalid bbox for region {region_idx}: {box}.")
        bboxes[region_idx] = [x1, y1, x2, y2]
    return bboxes


def declared_crop_regions(item: Mapping[str, Any], crop_token_ids: Sequence[int]) -> list[int]:
    """Region indices that will be feature-replayed for this item (sorted)."""
    if not item.get("feature_replay", True):
        return []
    regions = set(normalize_bboxes(item.get("bboxes"), crop_token_ids))
    for region_idx, mask in enumerate(item.get("masks") or []):
        if mask is not None and region_idx < len(crop_token_ids):
            regions.add(region_idx)
    return sorted(regions)


def crop_regions_in_prompt(
    prompt: str | Sequence[int],
    crop_token_ids: Sequence[int],
) -> list[int]:
    """Region indices whose ``<Object{k}>`` occurs in the prompt, by first occurrence."""
    first_pos: dict[int, int] = {}
    if isinstance(prompt, str):
        for match in _OBJECT_TOKEN_RE.finditer(prompt):
            idx = int(match.group(1))
            if idx < len(crop_token_ids):
                first_pos.setdefault(idx, match.start())
    else:
        id_to_idx = {tok: i for i, tok in enumerate(crop_token_ids)}
        for pos, tok in enumerate(prompt):
            if tok in id_to_idx:
                first_pos.setdefault(id_to_idx[tok], pos)
    return sorted(first_pos, key=first_pos.__getitem__)


def resolve_crop_order(
    item: Mapping[str, Any],
    prompt: str | Sequence[int],
    crop_token_ids: Sequence[int],
) -> list[int]:
    """Order in which the crop embeddings appear in the final prompt.

    Regions missing from the prompt are inserted right after
    ``<|vision_end|>`` (ascending), so they come first; the remaining ones
    follow their order of appearance in the prompt.
    """
    declared = declared_crop_regions(item, crop_token_ids)
    in_prompt = crop_regions_in_prompt(prompt, crop_token_ids)
    undeclared = [idx for idx in in_prompt if idx not in declared]
    if undeclared:
        raise ValueError(
            f"Prompt contains <Object{undeclared[0]}> but no mask/bbox was given for "
            f"region {undeclared[0]}."
        )
    missing = [idx for idx in declared if idx not in in_prompt]
    return missing + in_prompt
