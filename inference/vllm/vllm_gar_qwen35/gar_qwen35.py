"""GAR (Grasp Any Region) on top of vLLM's Qwen3.5 implementation.

Design
------
GAR adds two things to Qwen3.5:

1. *Mask injection*: a binary region mask is embedded by ``mask_patch_embed``
   and added to the vision tower right after ``patch_embed``.
2. *Feature replay*: for every region ``k`` the merged image features are
   ROI-Aligned to ``roi_output_size x roi_output_size`` tokens which replace
   the ``<Object{k}>`` placeholders of the prompt.

Both are expressed through vLLM's native multimodal contract so that
chunked prefill, prefix caching, the encoder cache, the processor cache and
continuous batching keep working:

* The single image item owns one ``PlaceholderRange`` that starts at its first
  ``<|image_pad|>`` and ends at its last ``<Object{k}>`` token. ``is_embed``
  selects the image pads and the crop tokens; text in between keeps its text
  embedding. The mRoPE positions only depend on the range offset and
  ``image_grid_thw``, so crop tokens keep 1D text positions as in training.
* ``embed_multimodal`` returns, per item, ``[image tokens; crop_{o0}; ...]``
  where ``o`` is the crop order of the prompt. The crop order and all region
  data are part of the item (and hence of its multimodal hash), so the encoder
  output is a pure function of the item.

Checkpoint-specific preprocessing is selected by GAR config fields:

* ``image_resample``: ``processor`` (HF processor resize) or ``pil_bicubic``
  (PIL resize to the smart-resize grid, as ``qwen_vl_utils`` does in training).
* ``mask_resample``: ``nearest`` or ``bicubic`` (visual prompt resized like an
  RGB image, then rounded and clamped like ``Qwen35GARForTraining._mask_embeds``).
* ``nomask_fill``: ``skip`` (no mask embedding), ``full`` (whole image is
  region 0) or ``empty`` (whole image is background) for mask-free images.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any
import os

import numpy as np
import torch
import torch.nn as nn
import torchvision
from PIL import Image
from transformers import BatchFeature
from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
from transformers.models.qwen3_vl import Qwen3VLProcessor

from vllm.config import VllmConfig
from vllm.model_executor.models.qwen2_vl import Qwen2VLMultiModalDataParser
from vllm.model_executor.models.qwen3_5 import (
    Qwen3_5ForCausalLM,
    Qwen3_5ForConditionalGeneration,
)
from vllm.model_executor.models.qwen3_vl import (
    Qwen3VLDummyInputsBuilder,
    Qwen3VLMultiModalProcessor,
    Qwen3VLProcessingInfo,
    Qwen3_VisionPatchEmbed,
    Qwen3_VisionTransformer,
)
from vllm.model_executor.models.utils import AutoWeightsLoader, WeightsMapper, maybe_prefix
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFieldConfig
from vllm.multimodal.parse import (
    ImageProcessorItems,
    ImageSize,
    MultiModalDataItems,
    ProcessorBatchItems,
)
from vllm.multimodal.processing import (
    ProcessorInputs,
    PromptReplacement,
    PromptUpdateDetails,
)
from vllm.multimodal.processing.processor import PlaceholderFeaturesInfo

from .gar_inputs import (
    declared_crop_regions,
    decode_mask,
    build_visual_prompt,
    mask_to_bbox,
    normalize_bboxes,
    normalize_region_item,
    resize_mask,
    resolve_crop_order,
)

GAR_REGIONS_KWARG = "gar_regions"


def _strip_gar_kwargs(kwargs: Mapping[str, object]) -> dict[str, object]:
    return {k: v for k, v in kwargs.items() if k != GAR_REGIONS_KWARG}


def _image_wh(image: object) -> tuple[int, int]:
    if isinstance(image, Image.Image):
        return image.size
    shape = tuple(getattr(image, "shape", ()))
    if len(shape) == 3 and shape[0] in (1, 3, 4):
        return int(shape[2]), int(shape[1])
    if len(shape) in (2, 3):
        return int(shape[1]), int(shape[0])
    raise TypeError(f"Unsupported image type for GAR: {type(image)}")


def _to_hashable(value: object) -> object:
    if value is None:
        return "<none>"
    if isinstance(value, Mapping):
        return {str(k): _to_hashable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_hashable(v) for v in value]
    if isinstance(value, bool):
        return int(value)
    return value


def crop_order_from_tensor(order: torch.Tensor | None) -> list[int]:
    if order is None:
        return []
    return [int(k) for k in torch.as_tensor(order).flatten().tolist() if k >= 0]


# --------------------------------------------------------------------------
# Input parsing
# --------------------------------------------------------------------------


class GARImageProcessorItems(ImageProcessorItems):
    """Image items that additionally carry per-image GAR region data."""

    def __init__(self, data: Sequence[object], extras: Sequence[Mapping[str, Any]]):
        super().__init__(data)
        if len(extras) != len(data):
            raise ValueError("Each GAR image item needs exactly one region entry.")
        self.extras = [dict(extra) for extra in extras]

    def _get_image(self, index: int) -> object:
        return ProcessorBatchItems.get(self, index)

    def get(self, index: int) -> object:
        image = self._get_image(index)
        extra = self.extras[index]
        return {"image": image, **extra} if extra else image

    def get_image_size(self, item_idx: int):
        image = self._get_image(item_idx)
        if image is None:
            raise ValueError(f"Cannot get size of cached image at {item_idx}")
        width, height = _image_wh(image)
        return ImageSize(width, height)

    def get_processor_data(self) -> Mapping[str, object]:
        return {
            "images": [self._get_image(i) for i in range(self.get_count())],
            "gar_items": list(self.extras),
        }

    def get_item_for_hash(self, index: int) -> object:
        raw = self.data[index]
        extra = self.extras[index]
        if not extra:
            return raw
        return {"image": raw, "gar": _to_hashable(extra)}


class GARQwen35MultiModalDataParser(Qwen2VLMultiModalDataParser):
    def _parse_image_data(self, data):
        if isinstance(data, Mapping) and "image" in data:
            if isinstance(data["image"], (list, tuple)):
                raise ValueError(
                    "A GAR image item must hold a single image; pass a list of "
                    "{'image': ..., 'masks': ...} dicts for multiple images."
                )
            return GARImageProcessorItems([data["image"]], [normalize_region_item(data)])

        if isinstance(data, (list, tuple)) and any(
            isinstance(item, Mapping) and "image" in item for item in data
        ):
            images, extras = [], []
            for item in data:
                if isinstance(item, Mapping):
                    images.append(item["image"])
                    extras.append(normalize_region_item(item))
                else:
                    images.append(item)
                    extras.append({})
            return GARImageProcessorItems(images, extras)

        return super()._parse_image_data(data)


@dataclass
class GARImagePromptDetails(PromptUpdateDetails[list[int]]):
    """Image placeholder that also records the crop order of its item."""

    crop_order: tuple[int, ...] = ()


# --------------------------------------------------------------------------
# Processing info / processor
# --------------------------------------------------------------------------


class GARQwen35ProcessingInfo(Qwen3VLProcessingInfo):
    def get_hf_config(self):
        return self.ctx.get_hf_config().mllm_config

    def get_gar_config(self):
        return self.ctx.get_hf_config()

    def get_hf_processor(self, **kwargs: object) -> Qwen3VLProcessor:
        kwargs = _strip_gar_kwargs(kwargs)
        return self.ctx.get_hf_processor(
            Qwen3VLProcessor,
            use_fast=kwargs.pop("use_fast", True),
            **kwargs,
        )

    def get_data_parser(self):
        return GARQwen35MultiModalDataParser(
            self.get_hf_config().vision_config.spatial_merge_size,
            video_needs_metadata=True,
            expected_hidden_size=self._get_expected_hidden_size(),
        )

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"image": None}

    @property
    def crop_token_ids(self) -> list[int]:
        return list(self.get_gar_config().crop_token_ids)

    @property
    def tokens_per_crop(self) -> int:
        side = int(getattr(self.get_gar_config(), "roi_output_size", 16))
        return side * side

    def get_mm_max_tokens_per_item(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
    ) -> Mapping[str, int]:
        max_crop_tokens = len(self.crop_token_ids) * self.tokens_per_crop
        return {"image": self.get_max_image_tokens() + max_crop_tokens}


class GARQwen35MultiModalProcessor(Qwen3VLMultiModalProcessor):
    # ---- request-level preparation ---------------------------------------

    def apply(self, inputs: ProcessorInputs, timing_ctx):
        return super().apply(self._attach_gar_regions(inputs), timing_ctx)

    def _attach_gar_regions(self, inputs: ProcessorInputs) -> ProcessorInputs:
        """Move API-level ``gar_regions`` into the image items and fix the crop order."""
        hf_kwargs = dict(inputs.hf_processor_mm_kwargs)
        api_regions = hf_kwargs.pop(GAR_REGIONS_KWARG, None)
        items = inputs.mm_data_items.get("image")

        if not isinstance(items, ImageProcessorItems):
            if api_regions is not None:
                raise ValueError(f"`{GAR_REGIONS_KWARG}` requires raw image inputs.")
            return replace(inputs, hf_processor_mm_kwargs=hf_kwargs)

        num_images = items.get_count()
        if isinstance(items, GARImageProcessorItems):
            extras = [dict(extra) for extra in items.extras]
        else:
            extras = [{} for _ in range(num_images)]

        if api_regions is not None:
            if isinstance(api_regions, Mapping):
                api_regions = [api_regions]
            if len(api_regions) != num_images:
                raise ValueError(
                    f"`{GAR_REGIONS_KWARG}` has {len(api_regions)} entries but the "
                    f"request has {num_images} images."
                )
            for idx, region in enumerate(api_regions):
                extras[idx].update(normalize_region_item(region))

        if not any(extras):
            return replace(inputs, hf_processor_mm_kwargs=hf_kwargs)

        crop_token_ids = self.info.crop_token_ids
        replay_items = [
            idx for idx, extra in enumerate(extras)
            if declared_crop_regions(extra, crop_token_ids)
        ]
        if replay_items and num_images != 1:
            raise ValueError(
                "GAR feature replay supports exactly one image per request "
                f"(got {num_images} images)."
            )
        for idx in replay_items:
            extra = extras[idx]
            order = resolve_crop_order(extra, inputs.prompt, crop_token_ids)
            if "crop_order" in extra and list(extra["crop_order"]) != order:
                raise ValueError(
                    f"crop_order={list(extra['crop_order'])} does not match the "
                    f"<Object*> order of the prompt ({order})."
                )
            extra["crop_order"] = order

        mm_uuid_items = inputs.mm_uuid_items
        if mm_uuid_items and mm_uuid_items.get("image") is not None:
            # A user uuid identifies the image only; region data must be hashed too.
            uuids = list(mm_uuid_items["image"])
            for idx, extra in enumerate(extras):
                if extra:
                    uuids[idx] = None
            mm_uuid_items = {**mm_uuid_items, "image": uuids}

        mm_data_items = MultiModalDataItems(
            {**inputs.mm_data_items, "image": GARImageProcessorItems(list(items.data), extras)}
        )
        return replace(
            inputs,
            mm_data_items=mm_data_items,
            mm_uuid_items=mm_uuid_items,
            hf_processor_mm_kwargs=hf_kwargs,
        )

    # ---- HF processing ------------------------------------------------------

    def _call_hf_processor(
        self,
        prompt: str,
        mm_data: Mapping[str, object],
        mm_kwargs: Mapping[str, object],
        tok_kwargs: Mapping[str, object],
    ) -> BatchFeature:
        mm_data = dict(mm_data)
        gar_items = mm_data.pop("gar_items", None)
        mm_kwargs = _strip_gar_kwargs(mm_kwargs)
        images = mm_data.get("images") or []
        if images:
            mm_data["images"] = [self._training_resize(image, mm_kwargs) for image in images]
        outputs = super()._call_hf_processor(prompt, mm_data, mm_kwargs, tok_kwargs)

        if not images:
            return outputs
        if gar_items is None:
            gar_items = [{} for _ in images]
        outputs.update(
            self._build_gar_inputs(images, gar_items, outputs["image_grid_thw"], mm_kwargs)
        )
        return outputs

    def _training_resize(self, image: object, mm_kwargs: Mapping[str, object]) -> object:
        if getattr(self.info.get_gar_config(), "image_resample", "processor") != "pil_bicubic":
            return image
        if not isinstance(image, Image.Image):
            return image
        image_processor = self.info.get_image_processor(**mm_kwargs)
        height, width = smart_resize(
            image.height,
            image.width,
            factor=image_processor.patch_size * image_processor.merge_size,
            min_pixels=image_processor.size["shortest_edge"],
            max_pixels=image_processor.size["longest_edge"],
        )
        image = image.convert("RGB")
        if image.size == (width, height):
            return image
        return image.resize((width, height), Image.BICUBIC)

    def _build_gar_inputs(
        self,
        images: Sequence[object],
        gar_items: Sequence[Mapping[str, Any]],
        image_grid_thw: torch.Tensor,
        mm_kwargs: Mapping[str, object],
    ) -> dict[str, torch.Tensor]:
        gar_config = self.info.get_gar_config()
        vision_config = self.info.get_hf_config().vision_config
        patch = vision_config.patch_size
        crop_token_ids = self.info.crop_token_ids
        num_crops = len(crop_token_ids)
        no_prompt_id = int(gar_config.prompt_numbers)
        mask_resample = getattr(gar_config, "mask_resample", "nearest")
        nomask_fill = getattr(gar_config, "nomask_fill", "skip")

        mask_chunks: list[torch.Tensor | None] = []
        pending_prompts: list[tuple[int, Image.Image, tuple[int, int, int]]] = []
        has_mask, bboxes, crop_orders = [], [], []

        for image_idx, (image, raw_item) in enumerate(zip(images, gar_items)):
            item = normalize_region_item(raw_item)
            thw = tuple(int(v) for v in image_grid_thw[image_idx].tolist())
            num_patches = thw[0] * thw[1] * thw[2]
            width, height = _image_wh(image)

            masks = [
                None if m is None else resize_mask(decode_mask(m), width, height)
                for m in item.get("masks", [])
            ]
            if len(masks) > no_prompt_id:
                raise ValueError(f"GAR supports at most {no_prompt_id} regions, got {len(masks)}.")
            box_map = normalize_bboxes(item.get("bboxes"), crop_token_ids)
            for region_idx, mask in enumerate(masks):
                if mask is None:
                    continue
                if not mask.any():
                    raise ValueError(f"Mask of region {region_idx} is empty.")
                if region_idx < num_crops:
                    box_map.setdefault(region_idx, mask_to_bbox(mask))

            if "global_mask_values" in item:
                mask_chunks.append(
                    self._legacy_mask_inputs(item["global_mask_values"], num_patches, no_prompt_id)
                )
                has_mask.append(True)
            elif any(mask is not None for mask in masks):
                visual_prompt = build_visual_prompt(masks, width, height, no_prompt_id, item.get("mask_order"))
                target_size = (thw[2] * patch, thw[1] * patch)
                # Single-channel resize is bit-identical to each channel of the RGB resize used in training.
                prompt_image = Image.fromarray(visual_prompt)
                if prompt_image.size != target_size:
                    resample = Image.BICUBIC if mask_resample == "bicubic" else Image.NEAREST
                    prompt_image = prompt_image.resize(target_size, resample)
                pending_prompts.append((len(mask_chunks), prompt_image, thw))
                mask_chunks.append(None)
                has_mask.append(True)
            else:
                fill = 1 if nomask_fill == "full" else 0
                mask_chunks.append(torch.full((num_patches, patch * patch), fill, dtype=torch.uint8))
                has_mask.append(nomask_fill != "skip")

            if item.get("feature_replay", True):
                order = list(item.get("crop_order", sorted(box_map)))
            else:
                order = []
            missing = [k for k in order if k not in box_map]
            if missing or len(set(order)) != len(order):
                raise ValueError(f"Invalid crop order {order} for regions {sorted(box_map)}.")
            bbox_tensor = torch.full((num_crops, 4), -1.0, dtype=torch.float32)
            order_tensor = torch.full((num_crops,), -1, dtype=torch.long)
            for pos, region_idx in enumerate(order):
                bbox_tensor[region_idx] = torch.tensor(box_map[region_idx])
                order_tensor[pos] = region_idx
            bboxes.append(bbox_tensor)
            crop_orders.append(order_tensor)

        if pending_prompts:
            self._encode_visual_prompts(pending_prompts, mask_chunks, mm_kwargs, no_prompt_id)

        return {
            "gar_mask_inputs": torch.cat(mask_chunks, dim=0),
            "gar_has_mask": torch.tensor(has_mask, dtype=torch.bool),
            "bboxes": torch.stack(bboxes),
            "gar_crop_order": torch.stack(crop_orders),
        }

    def _patch_layout(self) -> tuple[int, int, int]:
        vision_config = self.info.get_hf_config().vision_config
        return (
            vision_config.in_channels,
            vision_config.temporal_patch_size,
            vision_config.patch_size,
        )

    def _encode_visual_prompts(
        self,
        pending_prompts: list[tuple[int, Image.Image, tuple[int, int, int]]],
        mask_chunks: list[torch.Tensor | None],
        mm_kwargs: Mapping[str, object],
        no_prompt_id: int,
    ) -> None:
        """Patchify visual prompts in the image processor's patch order, keeping raw prompt ids.

        Only channel 0 of temporal frame 0 is used, so the single-channel prompt is
        laid out as (grid_h/m, grid_w/m, m, m, p, p) like ``Qwen2VLImageProcessor``.
        """
        _, _, patch = self._patch_layout()
        merge = int(self.info.get_image_processor(**mm_kwargs).merge_size)
        for slot, prompt, thw in pending_prompts:
            t, grid_h, grid_w = thw
            arr = np.asarray(prompt, dtype=np.uint8)
            if t != 1 or arr.shape != (grid_h * patch, grid_w * patch):
                raise RuntimeError(f"Visual prompt shape {arr.shape} != image grid {list(thw)}.")
            arr = arr.reshape(grid_h // merge, merge, patch, grid_w // merge, merge, patch)
            arr = arr.transpose(0, 3, 1, 4, 2, 5).reshape(grid_h * grid_w, patch * patch)
            prompt_ids = np.minimum(arr, no_prompt_id)
            mask_chunks[slot] = torch.from_numpy(np.ascontiguousarray(prompt_ids != no_prompt_id).astype(np.uint8))

    def _legacy_mask_inputs(
        self,
        global_mask_values: object,
        num_patches: int,
        no_prompt_id: int,
    ) -> torch.Tensor:
        """Convert normalized mask patches (mean=std=0.5) into binary patch masks."""
        channels, temporal, patch = self._patch_layout()
        if isinstance(global_mask_values, torch.Tensor):
            values = global_mask_values.detach().cpu().float()
        else:
            values = torch.as_tensor(np.asarray(global_mask_values), dtype=torch.float32)
        values = values.reshape(-1, channels * temporal * patch * patch)
        if values.shape[0] != num_patches:
            raise ValueError(
                f"global_mask_values has {values.shape[0]} patches, image has {num_patches}."
            )
        prompt_ids = torch.clamp(torch.round((values + 1.0) / 2.0 * 255.0), 0, no_prompt_id)
        prompt_ids = prompt_ids.reshape(num_patches, channels, temporal, patch, patch)[:, 0, 0]
        return (prompt_ids != no_prompt_id).reshape(num_patches, -1).to(torch.uint8)

    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        fields = dict(super()._get_mm_fields_config(hf_inputs, hf_processor_mm_kwargs))
        image_grid_thw = hf_inputs.get("image_grid_thw", torch.empty((0, 3)))
        if "gar_mask_inputs" in hf_inputs:
            fields["gar_mask_inputs"] = MultiModalFieldConfig.flat_from_sizes(
                "image", image_grid_thw.prod(-1)
            )
        for key in ("gar_has_mask", "bboxes", "gar_crop_order"):
            if key in hf_inputs:
                fields[key] = MultiModalFieldConfig.batched("image", keep_on_cpu=True)
        return fields

    # ---- prompt updates -----------------------------------------------------

    def _get_prompt_updates(self, mm_items, hf_processor_mm_kwargs, out_mm_kwargs):
        hf_processor_mm_kwargs = _strip_gar_kwargs(hf_processor_mm_kwargs)
        image_processor = self.info.get_image_processor(**hf_processor_mm_kwargs)
        image_token_id = self.info.get_hf_config().image_token_id
        merge_length = image_processor.merge_size**2

        def get_image_replacement(item_idx: int):
            out_item = out_mm_kwargs["image"][item_idx]
            grid_thw = out_item["image_grid_thw"].data
            num_tokens = int(grid_thw.prod()) // merge_length
            crop_order = ()
            if "gar_crop_order" in out_item:
                crop_order = tuple(crop_order_from_tensor(out_item["gar_crop_order"].data))
            return GARImagePromptDetails(
                full=[image_token_id] * num_tokens,
                crop_order=crop_order,
            )

        return [
            PromptReplacement(
                modality="image",
                target=[image_token_id],
                replacement=get_image_replacement,
            )
        ]

    def _maybe_apply_prompt_updates(
        self,
        mm_items,
        prompt_ids,
        mm_kwargs,
        mm_prompt_updates,
        is_update_applied,
    ):
        prompt_ids, mm_placeholders = super()._maybe_apply_prompt_updates(
            mm_items,
            prompt_ids,
            mm_kwargs,
            mm_prompt_updates,
            is_update_applied,
        )
        crop_orders = [
            tuple(getattr(updates[0].content, "crop_order", ())) if updates else ()
            for updates in mm_prompt_updates.get("image", [])
        ]
        return self._apply_crop_placeholders(prompt_ids, mm_placeholders, crop_orders)

    def _apply_crop_placeholders(
        self,
        prompt_ids: list[int],
        mm_placeholders: Mapping[str, list[PlaceholderFeaturesInfo]],
        crop_orders: Sequence[tuple[int, ...]],
    ) -> tuple[list[int], Mapping[str, list[PlaceholderFeaturesInfo]]]:
        """Expand/insert ``<Object{k}>`` tokens and extend the image placeholder over them."""
        crop_token_ids = self.info.crop_token_ids
        tokens_per_crop = self.info.tokens_per_crop
        id_to_region = {tok: idx for idx, tok in enumerate(crop_token_ids)}
        active = [idx for idx, order in enumerate(crop_orders) if order]

        if not active:
            if any(tok in id_to_region for tok in prompt_ids):
                raise ValueError(
                    "Prompt contains GAR crop tokens (<Object*>) but no region "
                    "mask/bbox was provided for the image."
                )
            return prompt_ids, mm_placeholders

        image_placeholders = list(mm_placeholders.get("image", []))
        if len(image_placeholders) != 1 or active != [0]:
            raise ValueError("GAR feature replay supports exactly one image per request.")
        order = list(crop_orders[0])
        placeholder = image_placeholders[0]
        start = placeholder.start_idx
        pads_end = start + placeholder.length

        if any(tok in id_to_region for tok in prompt_ids[:start]):
            raise ValueError("GAR crop tokens must appear after the image.")

        tail = prompt_ids[pads_end:]
        positions: dict[int, list[int]] = {idx: [] for idx in range(len(crop_token_ids))}
        for pos, tok in enumerate(tail):
            if tok in id_to_region:
                positions[id_to_region[tok]].append(pos)
        for region_idx, region_pos in positions.items():
            count = len(region_pos)
            if count not in (0, 1, tokens_per_crop):
                raise ValueError(
                    f"<Object{region_idx}> must appear 0, 1 or {tokens_per_crop} times, "
                    f"got {count}."
                )
            if count == tokens_per_crop and region_pos[-1] - region_pos[0] != count - 1:
                raise ValueError(f"The {count} <Object{region_idx}> tokens must be contiguous.")

        missing = [idx for idx in order if not positions[idx]]
        new_tail: list[int] = []
        rest = tail
        if missing:
            vision_end_id = self.info.get_hf_config().vision_end_token_id
            if not tail or tail[0] != vision_end_id:
                raise ValueError("Expected <|vision_end|> right after the image placeholder.")
            new_tail.append(tail[0])
            for region_idx in missing:
                new_tail.extend([crop_token_ids[region_idx]] * tokens_per_crop)
            rest = tail[1:]
        for tok in rest:
            region_idx = id_to_region.get(tok)
            if region_idx is not None and len(positions[region_idx]) == 1:
                new_tail.extend([tok] * tokens_per_crop)
            else:
                new_tail.append(tok)

        appearance: list[int] = []
        last_crop_pos = -1
        for pos, tok in enumerate(new_tail):
            region_idx = id_to_region.get(tok)
            if region_idx is None:
                continue
            last_crop_pos = pos
            if region_idx not in appearance:
                appearance.append(region_idx)
        if appearance != order:
            raise ValueError(
                f"Crop tokens appear in order {appearance} but the image item expects {order}."
            )

        new_ids = prompt_ids[:pads_end] + new_tail
        end = pads_end + last_crop_pos + 1
        range_tokens = new_ids[start:end]
        embed_ids = [self.info.get_hf_config().image_token_id] + [
            crop_token_ids[idx] for idx in order
        ]
        is_embed = torch.isin(torch.tensor(range_tokens), torch.tensor(embed_ids))
        new_placeholder = PlaceholderFeaturesInfo(
            modality="image",
            item_idx=placeholder.item_idx,
            start_idx=start,
            tokens=range_tokens,
            is_embed=is_embed,
        )
        return new_ids, {**mm_placeholders, "image": [new_placeholder]}


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------


class GARQwen35VisionTransformer(Qwen3_VisionTransformer):
    def forward(
        self,
        x: torch.Tensor,
        grid_thw: torch.Tensor | list[list[int]],
        *,
        encoder_metadata: dict[str, torch.Tensor] | None = None,
        mask_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden_states = x.to(device=self.device, dtype=self.dtype, non_blocking=True)
        hidden_states = self.patch_embed(hidden_states)
        if mask_embeds is not None:
            hidden_states = hidden_states + mask_embeds.to(
                device=hidden_states.device,
                dtype=hidden_states.dtype,
            )

        if encoder_metadata is None:
            grid_thw_list = grid_thw if isinstance(grid_thw, list) else grid_thw.tolist()
            encoder_metadata = self.prepare_encoder_metadata(grid_thw_list)

        hidden_states = hidden_states + encoder_metadata["pos_embeds"]
        hidden_states = hidden_states.unsqueeze(1)

        deepstack_feature_lists = []
        for layer_num, blk in enumerate(self.blocks):
            hidden_states = blk(
                hidden_states,
                cu_seqlens=encoder_metadata["cu_seqlens"],
                rotary_pos_emb_cos=encoder_metadata["rotary_pos_emb_cos"],
                rotary_pos_emb_sin=encoder_metadata["rotary_pos_emb_sin"],
                max_seqlen=encoder_metadata["max_seqlen"],
                sequence_lengths=encoder_metadata.get("sequence_lengths"),
            )
            if layer_num in self.deepstack_visual_indexes:
                deepstack_merger_idx = self.deepstack_visual_indexes.index(layer_num)
                deepstack_feature_lists.append(
                    self.deepstack_merger_list[deepstack_merger_idx](hidden_states)
                )
        hidden_states = self.merger(hidden_states)
        return torch.cat([hidden_states] + deepstack_feature_lists, dim=1)


@MULTIMODAL_REGISTRY.register_processor(
    GARQwen35MultiModalProcessor,
    info=GARQwen35ProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class GARQwen35Model(Qwen3_5ForConditionalGeneration):
    supports_multimodal_pruning = False

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "mllm.model.visual.": "visual.",
            "mllm.model.language_model.": "language_model.model.",
            "mllm.lm_head.": "language_model.lm_head.",
            "mask_patch_embed.": "mask_patch_embed.",
            # qwen35_gar_swift_plugin (Qwen35GARForTraining) checkpoints
            "model.model.visual.": "visual.",
            "model.model.language_model.": "language_model.model.",
            "model.lm_head.": "language_model.lm_head.",
            "mask_patch_embedding.": "mask_patch_embed.",
        }
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model"):
        nn.Module.__init__(self)
        gar_config = vllm_config.model_config.hf_config
        base_config = gar_config.mllm_config
        base_vllm_config = vllm_config.with_hf_config(
            base_config,
            architectures=["Qwen3_5ForConditionalGeneration"],
        )
        quant_config = vllm_config.quant_config
        multimodal_config = vllm_config.model_config.multimodal_config

        self.gar_config = gar_config
        self.config = base_config
        self.multimodal_config = multimodal_config
        self.use_data_parallel = multimodal_config.mm_encoder_tp_mode == "data"
        self.is_multimodal_pruning_enabled = False
        if self.use_data_parallel:
            raise NotImplementedError(
                "GAR does not support `--mm-encoder-tp-mode data`: mask embeddings "
                "and ROI features need the full per-image patch sequence."
            )
        if getattr(gar_config, "feature_replay_mode", "image") != "image":
            raise NotImplementedError("GAR plugin supports feature_replay_mode='image' only.")

        self.crop_token_ids = list(gar_config.crop_token_ids)
        self.roi_output_size = int(getattr(gar_config, "roi_output_size", 16))

        with self._mark_tower_model(vllm_config, {"image", "video"}):
            self.visual = GARQwen35VisionTransformer(
                base_config.vision_config,
                norm_eps=getattr(base_config, "rms_norm_eps", 1e-6),
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "visual"),
            )
            self.mask_patch_embed = Qwen3_VisionPatchEmbed(
                patch_size=base_config.vision_config.patch_size,
                temporal_patch_size=base_config.vision_config.temporal_patch_size,
                in_channels=base_config.vision_config.in_channels,
                hidden_size=base_config.vision_config.hidden_size,
            )
            for param in self.mask_patch_embed.parameters():
                nn.init.zeros_(param)

        with self._mark_language_model(vllm_config):
            self.language_model = Qwen3_5ForCausalLM(
                vllm_config=base_vllm_config,
                prefix=maybe_prefix(prefix, "language_model"),
            )

        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )

    def get_encoder_cudagraph_config(self):
        raise NotImplementedError(
            "GAR injects mask embeddings and ROI features inside embed_multimodal; "
            "disable `cudagraph_mm_encoder` for this model."
        )

    def _compute_mask_embeds(
        self,
        mask_inputs: torch.Tensor | None,
        has_mask: torch.Tensor | None,
        grid_thw: torch.Tensor,
    ) -> torch.Tensor | None:
        if mask_inputs is None or has_mask is None:
            return None
        has_mask = torch.as_tensor(has_mask, dtype=torch.bool).flatten().cpu()
        if not bool(has_mask.any()):
            return None

        vision_config = self.config.vision_config
        patch = vision_config.patch_size
        temporal = vision_config.temporal_patch_size
        channels = vision_config.in_channels
        num_patches = mask_inputs.shape[0]
        x = mask_inputs.to(device=self.visual.device, dtype=self.visual.dtype, non_blocking=True)
        x = x.view(num_patches, 1, 1, patch, patch).expand(
            num_patches, channels, temporal, patch, patch
        )
        mask_embeds = self.mask_patch_embed(x.reshape(num_patches, -1))

        if not bool(has_mask.all()):
            per_patch = has_mask.repeat_interleave(grid_thw.prod(-1).cpu())
            mask_embeds = mask_embeds * per_patch.to(mask_embeds.device, mask_embeds.dtype)[:, None]
        return mask_embeds

    def _feature_replay(
        self,
        image_embeds: torch.Tensor,
        grid_thw: torch.Tensor,
        bboxes: torch.Tensor,
        crop_order: Sequence[int],
    ) -> torch.Tensor:
        """ROI-Align every region in ``crop_order`` (same math as the HF model)."""
        side = self.roi_output_size
        merge = self.visual.spatial_merge_size
        h_merged = int(grid_thw[1]) // merge
        w_merged = int(grid_thw[2]) // merge
        channels = image_embeds.shape[-1]
        feat = image_embeds.view(h_merged, w_merged, channels).permute(2, 0, 1).unsqueeze(0)

        boxes = bboxes[list(crop_order)].to(torch.float32)
        scale = torch.tensor([w_merged, h_merged, w_merged, h_merged], dtype=torch.float32)
        rois = torch.cat([torch.zeros(len(crop_order), 1), boxes * scale], dim=1)
        roi_align = torchvision.ops.roi_align
        backend = os.environ.get("GAR_ROI_ALIGN_BACKEND", "native")
        if backend == "torch":
            # Some torchvision wheels omit kernels for newer GPU architectures.
            # Use torchvision's equivalent tensor implementation on the same GPU.
            # Unwrap its lazy compiler to keep eager inference eager.
            from inspect import unwrap
            from torchvision.ops.roi_align import _roi_align

            roi_feat = unwrap(_roi_align)(
                feat.float(), rois.to(feat.device), 1.0, side, side, 2, True
            )
            return roi_feat.permute(0, 2, 3, 1).reshape(-1, channels).to(image_embeds.dtype)
        if backend != "native":
            raise ValueError("GAR_ROI_ALIGN_BACKEND must be 'native' or 'torch'")
        roi_feat = roi_align(
            input=feat.float(),
            boxes=rois.to(feat.device),
            output_size=(side, side),
            spatial_scale=1.0,
            sampling_ratio=2,
            aligned=True,
        )
        return roi_feat.permute(0, 2, 3, 1).reshape(-1, channels).to(image_embeds.dtype)

    def embed_multimodal(self, **kwargs: object):
        if kwargs.get("pixel_values_videos") is not None or kwargs.get("video_embeds") is not None:
            raise NotImplementedError("GAR plugin supports image inputs only.")

        image_input = self._parse_and_validate_image_input(**kwargs)
        if image_input is None:
            return None
        if image_input["type"] != "pixel_values":
            return self._process_image_input(image_input)

        grid_thw = image_input["image_grid_thw"]
        if grid_thw.ndim != 2 or torch.any(grid_thw[:, 0] != 1):
            raise NotImplementedError("GAR plugin supports single-frame images only.")

        mask_embeds = self._compute_mask_embeds(
            kwargs.get("gar_mask_inputs"),
            kwargs.get("gar_has_mask"),
            grid_thw,
        )
        pixel_values = image_input["pixel_values"].type(self.visual.dtype)
        image_embeds = self.visual(pixel_values, grid_thw=grid_thw, mask_embeds=mask_embeds)

        merge = self.visual.spatial_merge_size
        sizes = (grid_thw.prod(-1) // merge // merge).tolist()
        per_image = image_embeds.split(sizes)

        bboxes = kwargs.get("bboxes")
        crop_orders = kwargs.get("gar_crop_order")
        outputs: list[torch.Tensor] = []
        for item_idx, embeds in enumerate(per_image):
            order = crop_order_from_tensor(crop_orders[item_idx]) if crop_orders is not None else []
            if not order:
                outputs.append(embeds)
                continue
            crops = self._feature_replay(
                embeds,
                grid_thw[item_idx],
                torch.as_tensor(bboxes[item_idx]).cpu(),
                order,
            )
            outputs.append(torch.cat([embeds, crops], dim=0))
        return tuple(outputs)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self, skip_prefixes=["mtp."])
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)
