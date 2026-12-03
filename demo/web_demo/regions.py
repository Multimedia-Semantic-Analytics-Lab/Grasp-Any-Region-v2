"""Image/region validation and GAR-Lite's training-aligned input protocol."""
from __future__ import annotations

import base64
import binascii
import io
import math
import re

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_IMAGE_BYTES = 12 * 1024 * 1024
MAX_PIXELS = 16_000_000
MAX_REGIONS = 5


def decode_image(value: str, *, mask: bool = False) -> Image.Image:
    if len(value) > MAX_IMAGE_BYTES * 4 // 3 + 256:
        raise ValueError("The image is too large. Use an image smaller than 12 MB.")
    try:
        raw = base64.b64decode(value.split(",", 1)[-1], validate=True)
        if len(raw) > MAX_IMAGE_BYTES:
            raise ValueError("The image is too large.")
        with Image.open(io.BytesIO(raw)) as image:
            if image.width * image.height > MAX_PIXELS:
                raise ValueError("The image exceeds 16 million pixels. Please resize it.")
            image.load()
            return (image if mask else ImageOps.exif_transpose(image)).convert("L" if mask else "RGB")
    except (binascii.Error, UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Cannot read the image. Upload a valid PNG, JPEG, or WebP file.") from exc


def encode_png(image: Image.Image) -> str:
    out = io.BytesIO()
    image.save(out, format="PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode("ascii")


def validate_box(box, size) -> tuple[int, int, int, int]:
    """Pixel xyxy, right/bottom EXCLUSIVE (the same convention as PIL.crop)."""
    if len(box) != 4 or not all(math.isfinite(x) for x in box):
        raise ValueError("A box must contain four valid coordinates.")
    x1, y1, x2, y2 = box
    width, height = size
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError("The box is outside the image or has zero area.")
    box = math.floor(x1), math.floor(y1), math.ceil(x2), math.ceil(y2)
    if box[2] - box[0] < 2 or box[3] - box[1] < 2:
        raise ValueError("The region is too small. Select at least 2 by 2 pixels.")
    return box


def region_masks(regions: list[dict], image: Image.Image) -> tuple[list, list]:
    masks, boxes = [], []
    for region in regions:
        if region.get("mask"):
            im = decode_image(region["mask"], mask=True)
            if im.size != image.size:
                raise ValueError("Mask dimensions must match the image. Select the region again.")
            mask = np.asarray(im) > 127
            ys, xs = np.nonzero(mask)
            if not len(xs):
                raise ValueError("The mask is empty. Select a region first.")
            box = validate_box([int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1], image.size)
        elif region.get("box") is not None:
            box = validate_box(region["box"], image.size)
            mask = np.zeros((image.height, image.width), dtype=bool)
            mask[box[1]:box[3], box[0]:box[2]] = True
        else:
            raise ValueError("Each region requires a box or mask.")
        masks.append(mask.astype(np.uint8))
        boxes.append(box)
    return masks, boxes


def make_question(question: str, count: int, task: str) -> str:
    question = question.strip()
    if not question:
        if task == "relation":
            names = ", ".join(f"<Prompt{i}>" for i in range(count))
            question = f"Describe the visible spatial relationships or interactions between {names}."
        elif task == "whole":
            question = "Describe this image in detail."
        elif count == 1:
            question = "Provide a detailed description of the region <Prompt0>."
        else:
            names = ", ".join(f"<Prompt{i}>" for i in range(count))
            question = f"Describe {names} respectively in detail, including their relationships."
    if any(x in question for x in ("<image>", "<bbox>", "<Object", "<|")):
        raise ValueError("Enter only your question. Image and region markup is added automatically.")
    refs = {int(i) for i in re.findall(r"<Prompt(\d+)>", question)}
    if any(i >= count for i in refs):
        raise ValueError("The question refers to a missing region. Check the <PromptN> indices.")
    if count and not refs:
        question += "\nTarget regions: " + ", ".join(f"<Prompt{i}>" for i in range(count)) + "."
    return question


def lite_messages(image: Image.Image, boxes: list, question: str, task: str) -> list[dict]:
    # Evaluation bbox endpoints are inclusive; canvas/PIL endpoints are exclusive.
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        values = [round(x1 / image.width * 1000), round(y1 / image.height * 1000),
                  round((x2 - 1) / image.width * 1000), round((y2 - 1) / image.height * 1000)]
        token = f"<Prompt{i}>"
        ref = f"{token}:<bbox>[{', '.join(map(str, values))}]</bbox>"
        if token in question:
            question = question.replace(token, ref, 1)
        else:
            question += f"\n{ref}"
    if task == "caption" and len(boxes) == 1:
        content = [{"type": "text", "text": "Original image:\n"}, {"type": "image", "image": image},
                   {"type": "text", "text": f"\n{question}\nCrop of <Prompt0> from the original image:\n"},
                   {"type": "image", "image": image.crop(boxes[0])}]
    else:
        content = [{"type": "image", "image": image}, {"type": "text", "text": question}]
    return [{"role": "user", "content": content}]
