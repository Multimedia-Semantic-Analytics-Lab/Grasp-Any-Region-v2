import os
from typing import Any, Dict, Sequence

import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoTokenizer


IGNORE_INDEX = -100
DEFAULT_MODEL_PATH = "Qwen/Qwen3.5-2B"


class Qwen35GARCollator:
    def __init__(self, model_path: str = DEFAULT_MODEL_PATH) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    @staticmethod
    def _squeeze(tensor: torch.Tensor) -> torch.Tensor:
        if tensor.ndim == 2 and tensor.shape[0] == 1:
            return tensor.squeeze(0)
        return tensor

    @staticmethod
    def _cat_optional(instances: Sequence[Dict[str, Any]], key: str):
        values = [instance[key] for instance in instances if instance.get(key) is not None]
        if not values:
            return None
        return torch.cat(values, dim=0)

    @staticmethod
    def _pad_and_cat_position_ids(position_ids_list: Sequence[torch.Tensor]) -> torch.Tensor:
        max_length = max(position_ids.shape[-1] for position_ids in position_ids_list)
        padded = []
        for position_ids in position_ids_list:
            pad_len = max_length - position_ids.shape[-1]
            padded.append(torch.nn.functional.pad(position_ids, (0, pad_len), "constant", 1))
        return torch.cat(padded, dim=1)

    def __call__(self, instances: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        input_ids = [self._squeeze(instance["input_ids"]) for instance in instances]
        labels = [self._squeeze(instance["labels"]) for instance in instances]
        attention_mask = [self._squeeze(instance["attention_mask"]) for instance in instances]
        batch = {
            "input_ids": pad_sequence(input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id),
            "labels": pad_sequence(labels, batch_first=True, padding_value=IGNORE_INDEX),
            "attention_mask": pad_sequence(attention_mask, batch_first=True, padding_value=0),
        }

        if any(instance.get("position_ids") is not None for instance in instances):
            position_ids = [instance["position_ids"] for instance in instances if instance.get("position_ids") is not None]
            if position_ids[0].ndim == 3:
                batch["position_ids"] = self._pad_and_cat_position_ids(position_ids)
            else:
                batch["position_ids"] = pad_sequence(
                    [self._squeeze(pos) for pos in position_ids],
                    batch_first=True,
                    padding_value=0,
                )
        if any(instance.get("mm_token_type_ids") is not None for instance in instances):
            mm_ids = [self._squeeze(instance["mm_token_type_ids"]) for instance in instances if instance.get("mm_token_type_ids") is not None]
            batch["mm_token_type_ids"] = pad_sequence(mm_ids, batch_first=True, padding_value=0)

        batch["pixel_values"] = self._cat_optional(instances, "pixel_values")
        batch["global_mask_values"] = self._cat_optional(instances, "global_mask_values")
        batch["image_grid_thw"] = self._cat_optional(instances, "image_grid_thw")
        batch["sample_image_counts"] = [
            int(instance["image_grid_thw"].shape[0]) if instance.get("image_grid_thw") is not None else 0
            for instance in instances
        ]
        # Per-image mask flags, flattened in the same image order as
        # image_grid_thw / global_mask_values. An image with has_mask=False gets
        # a plain Qwen forward (its mask_embed is zeroed out in the model).
        has_mask_flags: list = []
        for instance in instances:
            flags = instance.get("has_mask")
            if flags is None:
                n_imgs = int(instance["image_grid_thw"].shape[0]) if instance.get("image_grid_thw") is not None else 0
                flags = [True] * n_imgs
            has_mask_flags.extend(bool(f) for f in flags)
        batch["has_mask"] = has_mask_flags
        batch["bboxes"] = []
        for instance in instances:
            sample_bboxes = {}
            for key, value in (instance.get("bboxes") or {}).items():
                sample_bboxes[str(key)] = value if isinstance(value, torch.Tensor) else torch.tensor(value, dtype=torch.float32)
            batch["bboxes"].append(sample_bboxes)
        return batch


_COLLATOR = None


def qwen35_gar_collate(instances: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    global _COLLATOR
    if _COLLATOR is None:
        _COLLATOR = Qwen35GARCollator(os.environ.get("QWEN35_GAR_MODEL_PATH", DEFAULT_MODEL_PATH))
    return _COLLATOR(instances)

