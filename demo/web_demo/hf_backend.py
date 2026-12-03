"""Lazy, serialized HF inference using the current paper checkpoints."""
from __future__ import annotations

import gc
import hashlib
import logging
from pathlib import Path
import re
import sys

from regions import lite_messages
from paths import PROJECT_ROOT, RUNTIME_DIR

WORKSPACE = PROJECT_ROOT
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))
DEFAULT_MODELS = {
    f"gar-{kind}-{size}": (
        f"GAR-{'v2' if kind == 'v2' else 'Lite'} {size.upper()}",
        "gar" if kind == "v2" else "lite",
        f"laolida-w/GAR-{'v2' if kind == 'v2' else 'Lite'}-{size.upper()}",
    )
    for kind in ("v2", "lite")
    for size in ("2b", "4b", "9b")
}

LOG = logging.getLogger(__name__)


class Engine:
    def __init__(self, models=None, device="cuda:0", image_tokens=4352):
        self.models = models or DEFAULT_MODELS.copy()
        self.device, self.image_tokens = device, image_tokens
        self.active = None
        self.model = self.processor = self.mask_processor = None
        self.gar_model = None

    def unload(self):
        self.model = self.processor = self.mask_processor = None
        self.gar_model = None
        self.active = None
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def load(self, model_id):
        if self.active == model_id:
            return
        import torch
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
        label, kind, path = self.models[model_id]
        from inference.hf_inference import GARHF, resolve_model_path
        path = resolve_model_path(path)
        self.unload()
        LOG.info("Loading %s from %s", label, path)
        dtype = torch.float32 if self.device == "cpu" else torch.bfloat16
        if kind == "lite":
            processor = AutoProcessor.from_pretrained(path, local_files_only=True, fix_mistral_regex=False)
            model, info = Qwen3_5ForConditionalGeneration.from_pretrained(
                path, local_files_only=True, dtype=dtype, attn_implementation="sdpa", output_loading_info=True)
            if any(info.values()):
                raise RuntimeError(f"GAR-Lite checkpoint mismatch: {info}")
        else:
            self.gar_model = GARHF.from_pretrained(
                path, device=self.device, image_tokens=self.image_tokens,
                local_files_only=True, trust_remote_code=True)
            self.model, self.processor = self.gar_model.model, self.gar_model.processor
            self.active = model_id
            LOG.info("%s ready on %s", label, self.device)
            return
        self.model, self.processor = model.to(self.device).eval(), processor
        self.active = model_id
        LOG.info("%s ready on %s", label, self.device)

    def generate(self, model_id, image, masks, boxes, question, task, max_tokens):
        import torch
        from transformers import GenerationConfig
        self.load(model_id)
        kind = self.models[model_id][1]
        if kind == "lite":
            messages = lite_messages(image, boxes, question, task)
            for part in messages[0]["content"]:
                if part["type"] == "image":
                    part["max_pixels"] = self.image_tokens * 32 * 32
            from qwen_vl_utils import process_vision_info
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            images, _ = process_vision_info(messages, image_patch_size=16)
            inputs = self.processor(text=[text], images=images, do_resize=False, return_tensors="pt").to(self.device)
            config = GenerationConfig.from_model_config(self.model.config)
            config.max_new_tokens, config.do_sample, config.use_cache = max_tokens, False, True
            with torch.inference_mode():
                tokens = self.model.generate(**inputs, generation_config=config)[0, inputs["input_ids"].shape[-1]:]
        else:
            answer = self.gar_model.generate(image, masks, question, max_tokens)
            return {"answer": answer, "tokens": len(self.processor.tokenizer.encode(answer)), "truncated": False}
        answer = self.processor.tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.S).strip()
        if not answer:
            raise RuntimeError("The model returned an empty answer. Adjust the region or question and try again.")
        return {"answer": answer, "tokens": len(tokens), "truncated": len(tokens) >= max_tokens}


class Segmenter:
    """SAM runs on CPU by default. Cache one embedding, under the API lock."""
    def __init__(self, path="facebook/sam-vit-base", device="cpu"):
        self.path, self.device = path, device
        self.model = self.processor = None
        self.cache = None

    def _load(self):
        from transformers import SamModel, SamProcessor
        if self.model is None:
            LOG.info("Loading SAM: %s", self.path)
            self.processor = SamProcessor.from_pretrained(self.path)
            self.model = SamModel.from_pretrained(self.path).to(self.device).eval()

    def _inputs(self, image, points):
        self._load()
        key = hashlib.sha256(image.tobytes() + str(image.size).encode()).hexdigest()
        inputs = self.processor(image, input_points=[points], return_tensors="pt").to(self.device)
        if self.cache is None or self.cache[0] != key:
            self.cache = (key, self.model.get_image_embeddings(inputs["pixel_values"]))
        return inputs

    def predict(self, image, x, y):
        import torch
        with torch.inference_mode():
            inputs = self._inputs(image, [[[x, y]]])
            output = self.model(image_embeddings=self.cache[1], input_points=inputs["input_points"], multimask_output=True)
            masks = self.processor.image_processor.post_process_masks(
                output.pred_masks.cpu(), inputs["original_sizes"].cpu(), inputs["reshaped_input_sizes"].cpu())[0]
        index = output.iou_scores[0, 0].argmax().item()
        return masks[0, index].numpy().astype("uint8") * 255

    def prepare(self, image):
        """Segment once on a point grid; retain distinct, confident object masks."""
        import json
        import numpy as np
        import torch
        from PIL import Image
        from regions import encode_png

        key = hashlib.sha256(b"grid12-v1" + str(self.path).encode() + image.tobytes() + str(image.size).encode()).hexdigest()
        directory = RUNTIME_DIR / "cache" / "segmentation"
        path = directory / (key + ".json")
        if path.exists():
            return json.loads(path.read_text())
        points = [[[float(x), float(y)]] for y in (np.arange(12) + .5) * image.height / 12
                  for x in (np.arange(12) + .5) * image.width / 12]
        candidates = []
        with torch.inference_mode():
            for offset in range(0, len(points), 12):
                inputs = self._inputs(image, points[offset:offset + 12])
                output = self.model(image_embeddings=self.cache[1], input_points=inputs["input_points"], multimask_output=True)
                scores = output.iou_scores[0].cpu().numpy().reshape(-1)
                logits = output.pred_masks[0].flatten(0, 1)
                stability = ((logits > 1).sum((-2, -1)) / (logits > -1).sum((-2, -1)).clamp(min=1)).cpu().numpy()
                keep = np.flatnonzero((scores >= .82) & (stability >= .90))
                if not len(keep):
                    continue
                masks = self.processor.image_processor.post_process_masks(
                    logits[keep][None, None].cpu(), inputs["original_sizes"].cpu(), inputs["reshaped_input_sizes"].cpu())[0][0].numpy()
                for mask, index in zip(masks, keep):
                    area = int(mask.sum())
                    if area < max(20, image.width * image.height * .0003) or area > image.width * image.height * .98:
                        continue
                    # Compact raster used only for deduplication; returned masks retain full resolution.
                    small = np.asarray(Image.fromarray(mask).resize((128, 128), Image.Resampling.NEAREST)).astype(bool)
                    candidates.append((float(scores[index]), area, mask, small))
        selected = []
        for candidate in sorted(candidates, key=lambda row: row[0], reverse=True):
            if any((candidate[3] & old[3]).sum() / max(1, (candidate[3] | old[3]).sum()) > .85 for old in selected):
                continue
            selected.append(candidate)
            if len(selected) >= 64:
                break
        result = {"masks": [encode_png(Image.fromarray(row[2].astype("uint8") * 255))
                            for row in sorted(selected, key=lambda row: row[1])]}
        directory.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(result))
        temporary.replace(path)
        return result
