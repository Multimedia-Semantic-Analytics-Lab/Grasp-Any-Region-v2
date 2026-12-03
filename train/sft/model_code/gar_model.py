"""Self-contained GAR runtime shipped alongside the model weights."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import re
import warnings

import numpy as np
import torch
from accelerate import init_empty_weights
from safetensors.torch import load_file
from transformers import AutoProcessor, GenerationConfig, Qwen3_5Config
from transformers.image_utils import PILImageResampling

from .modeling_gar_qwen35 import Qwen35GARForTraining
from .processing_gar import (
    build_sample, build_visual_prompt_multi, clean_generation_text,
    decode_region_generation, replay_inputs_embeds, to_device,
)


class _GARForInference(Qwen35GARForTraining):
    """Keep inference usable on GPUs absent from torchvision's compiled kernels."""

    _roi_align_cpu = False

    def _feature_replay(self, bbox, image_features, image_grid_thw):
        if not self._roi_align_cpu:
            try:
                return super()._feature_replay(bbox, image_features, image_grid_thw)
            except RuntimeError as error:
                if image_features.device.type != "cuda" or "no kernel image" not in str(error):
                    raise
                warnings.warn("torchvision ROIAlign has no kernel for this GPU; using CPU ROIAlign "
                              "with the same parameters. Vision and language inference remain on GPU.",
                              RuntimeWarning, stacklevel=2)
                self._roi_align_cpu = True
        return super()._feature_replay(bbox, image_features.cpu(), image_grid_thw.cpu()).to(image_features.device)


class GARModel:
    """Load and run GAR using only files in the supplied model directory."""

    @classmethod
    def from_pretrained(cls, model_path, **kwargs):
        return cls(model_path, **kwargs)

    def __init__(self, model_path, *, device="cuda:0", image_tokens=4352):
        path = Path(model_path).resolve()
        self.model_path = path
        config = json.loads((path / "config.json").read_text())
        if "mllm_config" not in config:
            raise ValueError("The model package must contain mllm_config; re-export the checkpoint.")
        base_config = Qwen3_5Config(**config["mllm_config"])
        # The tokenizer is Qwen, not Mistral; keep its saved pre-tokenization regex.
        self.processor = AutoProcessor.from_pretrained(path, trust_remote_code=True, local_files_only=True,
                                                       fix_mistral_regex=False)
        self.mask_processor = AutoProcessor.from_pretrained(path, trust_remote_code=True, local_files_only=True,
                                                            fix_mistral_regex=False)
        # Keep the existing HF evaluation protocol; these pixels encode mask labels.
        self.mask_processor.image_processor.resample = PILImageResampling.NEAREST
        if image_tokens <= 0:
            raise ValueError("image_tokens must be positive.")
        self.image_tokens = image_tokens
        tok = self.processor.tokenizer
        if "mllm_config" in config and base_config.text_config.vocab_size != len(tok):
            raise ValueError("Exported config and tokenizer vocabulary sizes disagree.")
        base_config.text_config.vocab_size = len(tok)
        base_config._attn_implementation = "sdpa"
        base_config.vision_config._attn_implementation = "sdpa"
        base_config.text_config._attn_implementation = "sdpa"
        device = torch.device(device)
        dtype = torch.float32 if device.type == "cpu" else torch.bfloat16
        with init_empty_weights(include_buffers=False):
            self.model = _GARForInference(
                model_config=base_config, torch_dtype=dtype,
                prompt_numbers=config.get("prompt_numbers", 5), roi_output_size=config.get("roi_output_size", 16),
                add_special_tokens=False, prompt_special_tokens=len(tok.encode("<Prompt0>", add_special_tokens=False)) == 1,
            )
        before = len(tok)
        self.model.prepare_tokenizer(tok)
        if len(tok) != before:
            raise ValueError("Checkpoint tokenizer is missing GAR object tokens.")
        if config.get("crop_token_ids") and config["crop_token_ids"] != list(self.model.crop_token_ids):
            raise ValueError("Exported config and tokenizer GAR object token IDs disagree.")
        index = path / "model.safetensors.index.json"
        files = sorted(set(json.loads(index.read_text())["weight_map"].values())) if index.exists() else ["model.safetensors"]
        weights = {}
        for file in files:
            weights.update(load_file(str(path / file)))
        missing, unexpected = self.model.load_state_dict(weights, strict=False, assign=True)
        if base_config.text_config.tie_word_embeddings:
            missing = [key for key in missing if key != "model.lm_head.weight"]
            self.model.model.tie_weights()
        if missing or unexpected:
            raise ValueError(f"Checkpoint mismatch: missing={missing}, unexpected={unexpected}")
        self.loading_info = {"missing_keys": missing, "unexpected_keys": unexpected, "tensor_count": len(weights)}
        del weights
        self.model.to(device=device, dtype=dtype).eval()
        if (path / "generation_config.json").is_file():
            self.generation_config = GenerationConfig.from_pretrained(path, local_files_only=True)
        else:
            self.generation_config = GenerationConfig.from_model_config(self.model.model.config)
            # Chat replies finish with im_end, not just the base endoftext token.
            eos = self.generation_config.eos_token_id
            eos = [] if eos is None else ([eos] if isinstance(eos, int) else list(eos))
            if tok.eos_token_id is not None and tok.eos_token_id not in eos:
                eos.append(tok.eos_token_id)
            self.generation_config.eos_token_id = eos or None

    def generate(self, image, masks, prompt, max_new_tokens=512, *, single_region=False):
        """Accept a PIL RGB image and binary masks ordered as <Prompt0>, <Prompt1>, ..."""
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive.")
        if single_region and len(masks) != 1:
            raise ValueError("single_region requires exactly one mask.")
        if not 1 <= len(masks) <= self.model.prompt_numbers:
            raise ValueError(f"Select between 1 and {self.model.prompt_numbers} masks.")
        if any(np.asarray(m).shape != (image.height, image.width) or not np.asarray(m).any() for m in masks):
            raise ValueError("Masks must be nonempty and match the image size.")
        refs = {int(x) for x in re.findall(r"<Prompt(\d+)>", prompt)}
        if any(x >= len(masks) for x in refs):
            raise ValueError("Prompt references a missing mask.")
        visual, question, boxes = build_visual_prompt_multi(
            image, masks, prompt, self.processor, self.model.prompt_numbers, self.model.roi_output_size ** 2,
            single_prompt_index=0 if single_region else None,
        )
        batch = build_sample(image, visual, question, boxes, self.processor, self.mask_processor,
                                     max_pixels=self.image_tokens * 1024,
                                     merge_size=self.processor.image_processor.merge_size)
        batch = to_device(batch, self.model.device)
        cfg = deepcopy(self.generation_config)
        cfg.max_new_tokens = max_new_tokens
        cfg.do_sample = False
        cfg.use_cache = True
        with torch.inference_mode():
            embeds = replay_inputs_embeds(self.model, batch)
            tokens = self.model.model.generate(inputs_embeds=embeds, attention_mask=batch["attention_mask"],
                                               position_ids=batch["position_ids"], generation_config=cfg)[0]
        return clean_generation_text(decode_region_generation(self.processor.tokenizer, tokens))
