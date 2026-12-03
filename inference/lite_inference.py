#!/usr/bin/env python3
"""Quick-start inference for GAR-Lite (unmodified native Qwen3.5 student).

Supports:
1) Single-region detailed captioning using the Crop50 protocol ([Image, BBox, Crop]).
2) Multi-region relational VQA / captioning using native textual bounding boxes ([Image, BBox]).
This CLI uses HuggingFace Transformers. For resident vLLM serving, use
`inference/vllm/serve_models.sh`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

from PIL import Image


def normalize_bbox_1000(box: List[float], width: int, height: int) -> List[int]:
    x1, y1, x2, y2 = box
    return [
        max(0, min(1000, round(x1 / width * 1000))),
        max(0, min(1000, round(y1 / height * 1000))),
        max(0, min(1000, round(x2 / width * 1000))),
        max(0, min(1000, round(y2 / height * 1000))),
    ]


def build_messages(
    image: Image.Image,
    bboxes_px: List[List[float]],
    mode: str,
    prompt: str | None,
    normalized: bool = False,
):
    w, h = image.size
    if not bboxes_px: raise ValueError("At least one bounding box is required.")
    import math
    for box in bboxes_px:
        if len(box)!=4 or not all(math.isfinite(v) for v in box): raise ValueError("Each box needs four finite coordinates.")
        width,height=(1000,1000) if normalized else (w,h)
        if not (0<=box[0]<box[2]<=width and 0<=box[1]<box[3]<=height): raise ValueError("Invalid or out-of-image box.")
    norm_boxes = [
        [int(v) for v in b] if normalized else normalize_bbox_1000(b, w, h)
        for b in bboxes_px
    ]
    box_tags = [f"<Prompt{i}>: <bbox>{b}</bbox>" for i, b in enumerate(norm_boxes)]

    if mode == "detailed_caption":
        if len(bboxes_px) != 1:
            raise ValueError("detailed_caption mode expects exactly 1 bounding box.")
        b = bboxes_px[0]
        if normalized:
            crop_box = (
                int(b[0] / 1000 * w),
                int(b[1] / 1000 * h),
                int(b[2] / 1000 * w),
                int(b[3] / 1000 * h),
            )
        else:
            crop_box = (int(b[0]), int(b[1]), int(b[2]), int(b[3]))
        crop_img = image.crop(crop_box)
        user_text = f"{box_tags[0]}\n" + (prompt or "Describe the region <Prompt0> in detail, using the cropped view for fine-grained visual details.")
        content = [
            {"type": "image", "image": image},
            {"type": "image", "image": crop_img},
            {"type": "text", "text": user_text},
        ]
    else:
        prefix = "\n".join(box_tags)
        default_q = "Describe the interactions and spatial relationships among the prompted regions."
        user_text = f"{prefix}\n{prompt or default_q}"
        content = [
            {"type": "image", "image": image},
            {"type": "text", "text": user_text},
        ]

    return [{"role": "user", "content": content}]


def main():
    parser = argparse.ArgumentParser(description="GAR-Lite native Qwen3.5 inference")
    parser.add_argument("--model-path", type=str, default="laolida-w/GAR-Lite-4B")
    parser.add_argument("--image", type=Path, required=True, help="Path to input image")
    parser.add_argument(
        "--bboxes",
        type=str,
        required=True,
        help="JSON list of pixel bounding boxes [[x1, y1, x2, y2], ...]",
    )
    parser.add_argument(
        "--normalized",
        action="store_true",
        help="Set if --bboxes are already normalized to [0, 1000]",
    )
    parser.add_argument(
        "--mode",
        choices=("detailed_caption", "vqa", "relation"),
        default="detailed_caption",
        help="detailed_caption uses [Image, BBox, Crop]; vqa/relation uses [Image, BBox]",
    )
    parser.add_argument("--prompt", type=str, default=None, help="Custom question/instruction")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    args = parser.parse_args()

    image = Image.open(args.image).convert("RGB")
    bboxes = json.loads(args.bboxes)
    messages = build_messages(image, bboxes, args.mode, args.prompt, args.normalized)

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from qwen_vl_utils import process_vision_info

    processor = AutoProcessor.from_pretrained(args.model_path)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    ).eval()

    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    image_inputs, video_inputs = process_vision_info(messages, image_patch_size=16)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        do_resize=False,
        return_tensors="pt",
    ).to(model.device)

    with torch.inference_mode():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
        )
    trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
    output_text = processor.batch_decode(trimmed, skip_special_tokens=True)[0]
    print(output_text.strip())


if __name__ == "__main__":
    main()
