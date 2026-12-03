"""Shared mask/RoI preprocessing used by GAR-v2 HF inference."""
from __future__ import annotations
import re
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
from PIL import Image
from qwen_vl_utils import process_vision_info
from .modeling_gar_qwen35 import Qwen35GARForTraining
from .rope2d import get_rope_index_35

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

def image_content(image: Image.Image, max_pixels: int) -> Dict[str, Any]:
    content = {"type": "image", "image": image}
    if max_pixels > 0:
        content["max_pixels"] = max_pixels
    return content

def qwen35_infer_preprocess(messages, processor) -> Dict[str, Any]:
    if process_vision_info is None:
        raise ImportError("qwen_vl_utils is required for Qwen3.5 visual preprocessing") from _QWEN_VL_UTILS_ERROR
    # Checkpoint templates have different defaults; match non-thinking training.
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    images, videos = process_vision_info(messages, image_patch_size=16)
    inputs = processor(
        text=text,
        images=images,
        videos=videos,
        do_resize=False,
        return_tensors="pt",
    )
    if isinstance(inputs["input_ids"], list):
        inputs["input_ids"] = torch.tensor(inputs["input_ids"]).unsqueeze(0)
    return inputs

def build_visual_prompt_multi(
    image: Image.Image,
    masks: List[np.ndarray],
    question: str,
    processor,
    prompt_numbers: int,
    roi_token_count: int,
    *,
    single_prompt_index: Optional[int] = None,
) -> Tuple[Image.Image, str, Dict[str, Tuple[float, float, float, float]]]:
    """Build the mask channel, the region-augmented question and the bbox dict.

    Returns (visual_prompt_image, final_question, bboxes).

    ``single_prompt_index`` (dlc path) forces the one mask onto <Prompt_i> and
    keeps the question verbatim (already contains the region block). For the GAR
    path we derive the referenced prompt indices from the question text; if the
    question references no <Prompt> (e.g. simple/vqa on a single region) we fall
    back to sequential indices 0..len(masks)-1 and prepend the region block.
    """
    visual_prompt_ids = {f"<Prompt{i}>": i for i in range(prompt_numbers)}
    visual_prompt_ids["<NO_Prompt>"] = prompt_numbers
    object_token_ids = [
        processor.tokenizer.convert_tokens_to_ids(f"<Object{i}>")
        for i in range(prompt_numbers)
    ]
    no_prompt_id = visual_prompt_ids["<NO_Prompt>"]

    if single_prompt_index is not None:
        referenced = [single_prompt_index]
        prepend_block = False
    else:
        referenced = sorted(
            {int(d) for d in re.findall(r"<Prompt(\d+)>", question)}
        )
        if not referenced:
            referenced = list(range(len(masks)))
        prepend_block = True

    # region block that lists every referenced (in-range) prompt
    objects_desc = "There are some objects I am curious about: "
    sub_image_desc = ""

    filled = -1 * np.ones((image.height, image.width), dtype=np.int16)
    bboxes: Dict[str, Tuple[float, float, float, float]] = {}
    used = 0
    for prompt_idx in referenced:
        if prompt_idx >= prompt_numbers or prompt_idx >= len(masks):
            continue
        mask_np = np.asarray(masks[prompt_idx], dtype=np.uint8)
        if mask_np.shape[:2] != (image.height, image.width):
            mask_np = np.asarray(
                Image.fromarray(mask_np).resize(image.size, Image.NEAREST), dtype=np.uint8
            )
        prompt_id = visual_prompt_ids.get(f"<Prompt{prompt_idx}>", no_prompt_id)
        filled[(filled == -1) & mask_np.astype(bool)] = prompt_id
        coords = np.argwhere(mask_np)
        if coords.size == 0:
            continue
        y_min, x_min = coords.min(axis=0)
        y_max, x_max = coords.max(axis=0)
        bboxes[str(object_token_ids[prompt_idx])] = (
            float(x_min) / image.width,
            float(y_min) / image.height,
            float(x_max) / image.width,
            float(y_max) / image.height,
        )
        prompt_token = f"<Prompt{prompt_idx}>"
        objects_desc += f"{prompt_token}; "
        sub_image_desc += f"{prompt_token}: {('<Object' + str(prompt_idx) + '>') * roi_token_count}\n"
        used += 1

    if used == 0:
        raise ValueError("No in-range mask/prompt for this item.")

    filled[filled == -1] = no_prompt_id
    visual_prompt = Image.fromarray(filled.astype(np.uint8))

    if prepend_block:
        final_question = objects_desc + "\n" + sub_image_desc + "\n" + question
    else:
        final_question = question
    return visual_prompt, final_question, bboxes

def build_sample(
    image: Image.Image,
    visual_prompt: Image.Image,
    question: str,
    bboxes: Dict[str, Any],
    processor,
    processor_mask,
    *,
    max_pixels: int,
    merge_size: int,
) -> Dict[str, Any]:
    messages = [{
        "role": "user",
        "content": [image_content(image, max_pixels), {"type": "text", "text": question}],
    }]
    mask_messages = [{
        "role": "user",
        "content": [image_content(visual_prompt, max_pixels), {"type": "text", "text": question}],
    }]

    inputs = qwen35_infer_preprocess(messages, processor)
    mask_inputs = qwen35_infer_preprocess(mask_messages, processor_mask)
    if not torch.equal(inputs["input_ids"], mask_inputs["input_ids"]):
        raise ValueError("Image and mask prompts produced different input_ids.")
    if not torch.equal(inputs["attention_mask"], mask_inputs["attention_mask"]):
        raise ValueError("Image and mask prompts produced different attention_mask.")

    image_grid_thw = inputs.get("image_grid_thw")
    video_grid_thw = inputs.get("video_grid_thw")
    mm_token_type_ids = torch.zeros_like(inputs["input_ids"])
    image_token_id = getattr(processor.tokenizer, "image_token_id", None)
    video_token_id = getattr(processor.tokenizer, "video_token_id", None)
    if image_token_id is not None:
        mm_token_type_ids[inputs["input_ids"] == image_token_id] = 1
    if video_token_id is not None:
        mm_token_type_ids[inputs["input_ids"] == video_token_id] = 2

    position_ids, _ = get_rope_index_35(
        merge_size,
        inputs["input_ids"],
        mm_token_type_ids=mm_token_type_ids,
        image_grid_thw=image_grid_thw,
        video_grid_thw=video_grid_thw,
        attention_mask=inputs["attention_mask"],
    )
    return {
        "input_ids": inputs["input_ids"],
        "attention_mask": inputs["attention_mask"],
        "position_ids": position_ids,
        "mm_token_type_ids": mm_token_type_ids,
        "pixel_values": inputs.get("pixel_values"),
        "global_mask_values": mask_inputs.get("pixel_values"),
        "image_grid_thw": image_grid_thw,
        "bboxes": [bboxes],
        "sample_image_counts": [int(image_grid_thw.shape[0]) if image_grid_thw is not None else 0],
    }

def to_device(batch: Dict[str, Any], device: torch.device):
    moved = {}
    for key, value in batch.items():
        moved[key] = value.to(device) if isinstance(value, torch.Tensor) else value
    return moved

def replay_inputs_embeds(model: Qwen35GARForTraining, batch: Dict[str, Any]) -> torch.Tensor:
    input_ids = batch["input_ids"]
    pixel_values = batch["pixel_values"].to(model.device)
    image_grid_thw = batch["image_grid_thw"].to(model.device)
    global_mask_values = batch["global_mask_values"].to(model.device)

    inputs_embeds = model.model.model.get_input_embeddings()(input_ids)
    mask_embeds = model._mask_embeds(global_mask_values)
    image_features_list = model._get_image_features(pixel_values, image_grid_thw, mask_embeds)
    image_features = torch.cat(image_features_list, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
    image_mask, _ = model.model.model.get_placeholder_mask(
        input_ids,
        inputs_embeds=inputs_embeds,
        image_features=image_features,
    )
    inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_features)

    sample_inputs_embeds = inputs_embeds[0]
    sample_input_ids = input_ids[0]
    source_image_features = image_features_list[0]
    source_grid = image_grid_thw[0]
    sample_bboxes = batch["bboxes"][0]
    for token_id in model.crop_token_ids:
        if token_id not in sample_input_ids:
            continue
        bbox = sample_bboxes.get(str(token_id))
        if bbox is None:
            continue
        roi_features = model._feature_replay(bbox, source_image_features, source_grid)
        roi_mask = model._placeholder_mask(sample_input_ids, sample_inputs_embeds, roi_features, token_id)
        sample_inputs_embeds = sample_inputs_embeds.masked_scatter(
            roi_mask,
            roi_features.to(sample_inputs_embeds.device, sample_inputs_embeds.dtype),
        )
    return sample_inputs_embeds.unsqueeze(0)
