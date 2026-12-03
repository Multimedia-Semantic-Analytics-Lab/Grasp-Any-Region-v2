"""Validate prepared OPD records without constructing teacher supervision."""
import json
from pathlib import Path

CAPTION_POOLS = {"caption", "caption_dam", "region_caption"}


def decoded(value, default):
    return json.loads(value) if isinstance(value, str) and value else (default if value is None or value == "" else value)


def pool(row):
    if row["data_source"] == "wholeimage":
        return "general"
    return "caption" if row.get("extra_info", {}).get("pool") in CAPTION_POOLS else "region"


def validate_row(row, check_paths=True):
    source = row.get("data_source")
    if source not in {"region", "wholeimage"}:
        raise ValueError(f"Unknown data_source: {source!r}")
    messages = row.get("prompt")
    if not messages or any(m.get("role") not in {"system", "user"} or not isinstance(m.get("content"), str) for m in messages):
        raise ValueError("prompt must contain only system/user text messages, without assistant answers")
    images = row.get("images") or []
    if sum(m["content"].count("<image>") for m in messages) != len(images):
        raise ValueError("Student image placeholder count does not match images")
    if not images:
        raise ValueError("MoPD requires an original image")
    if row.get("reward_model", {}).get("ground_truth"):
        raise ValueError("Task ground_truth must be empty for pure OPD")
    paths = [im["image"] for im in images]
    candidates = decoded(row.get("crop_candidates"), [])
    if row.get("crop_force", -1) not in (-1, 0, 1):
        raise ValueError("crop_force must be -1 (sample), 0, or 1")
    for crop in candidates:
        if not crop.get("region") or not crop.get("path"):
            raise ValueError("Each crop needs region and path")
        if f"<{crop['region']}>" not in "\n".join(m["content"] for m in messages):
            raise ValueError("Crop region is missing from the student prompt")
        paths.append(crop["path"])
    teacher_prompt = decoded(row.get("teacher_prompt"), [])
    if source == "region":
        if not teacher_prompt or not row.get("teacher_image") or row.get("gar_mask_mode") != "region_rle":
            raise ValueError("Region rows require independent teacher_prompt, teacher_image, and region_rle masks")
        if any(m.get("role") not in {"system", "user"} or not isinstance(m.get("content"), str) for m in teacher_prompt):
            raise ValueError("Teacher prompt must not contain an assistant answer")
        if sum(m["content"].count("<image>") for m in teacher_prompt) != 1:
            raise ValueError("GAR teacher uses one original image")
        if not decoded(row.get("gar_mask_rle"), {}) or not decoded(row.get("bboxes"), {}):
            raise ValueError("Region masks and teacher-token-ID bbox mapping must be nonempty")
        for key, bbox in decoded(row["bboxes"], {}).items():
            int(key)
            if len(bbox) != 4 or not (0 <= bbox[0] < bbox[2] <= 1000 and 0 <= bbox[1] < bbox[3] <= 1000):
                raise ValueError(f"Invalid normalized teacher bbox: {bbox}")
        paths.append(row["teacher_image"])
        if pool(row) == "caption" and not candidates:
            raise ValueError("Caption rows require crop_candidates for crop50")
    elif teacher_prompt or row.get("gar_mask_mode") or candidates:
        raise ValueError("General rows must not carry a GAR prefix, masks, or region crops")
    if check_paths:
        for path in paths:
            if not Path(path).is_file():
                raise FileNotFoundError(path)
    return paths
