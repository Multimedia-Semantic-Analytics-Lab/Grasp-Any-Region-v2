"""Only augment the student prefix; preserve teacher fields and the source row."""
from copy import deepcopy
import random

from train.opd.data.schema import decoded


def sample_student_row(row, with_crop=None, rng=None):
    result = deepcopy(row)
    candidates = decoded(result.get("crop_candidates"), [])
    force = result.get("crop_force", -1)
    if with_crop is None and force in (0, 1):
        with_crop = bool(force)
    use_crop = bool(candidates) and ((rng or random).random() < 0.5 if with_crop is None else bool(with_crop))
    if use_crop:
        message = next(m for m in result["prompt"] if "<image>" in m["content"] and m["role"] == "user")
        message["content"] = message["content"].replace("<image>", "Original image:\n<image>", 1)
        for crop in candidates:
            message["content"] += f"\nCrop of <{crop['region']}> from the original image:\n<image>"
            result["images"].append({"image": crop["path"], "min_pixels": 4096, "max_pixels": 4456448})
    result["student_crop_applied"] = use_crop
    if sum(m["content"].count("<image>") for m in result["prompt"]) != len(result["images"]):
        raise ValueError("Crop augmentation changed image/prompt alignment")
    return result
