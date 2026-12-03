import os
from collections import OrderedDict
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torchvision
from transformers import Qwen3_5ForConditionalGeneration
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionPatchEmbed
try:
    from transformers import Qwen3_5MoeForConditionalGeneration
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeVisionPatchEmbed
except Exception:  # pragma: no cover - only required for MoE model_type.
    Qwen3_5MoeForConditionalGeneration = None
    Qwen3_5MoeVisionPatchEmbed = None


DEFAULT_MODEL_PATH = "Qwen/Qwen3.5-2B"
DEFAULT_MOE_MODEL_PATH = "Qwen/Qwen3.5-35B-A3B"


class Qwen35GARForTraining(nn.Module):
    """GAR feature replay wrapper for image-only Qwen3.5 training.

    This is a direct rewrite of the original PerceptionLM GAR idea:
    build a zero-initialized mask patch embedding, inject it into the visual
    patch stream, then replace repeated object placeholder tokens with ROI
    aligned image features before the language model forward.
    """

    supports_gradient_checkpointing = True

    def __init__(
        self,
        model_path: str = DEFAULT_MODEL_PATH,
        *,
        prompt_numbers: int = 5,
        roi_output_size: int = 16,
        freeze_llm: bool = False,
        freeze_visual_encoder: bool = False,
        add_special_tokens: bool = True,
        prompt_special_tokens: Optional[bool] = None,
        torch_dtype: Optional[torch.dtype] = None,
        model_kwargs: Optional[Dict] = None,
        model_config=None,
        moe: bool = False,
    ) -> None:
        super().__init__()
        if moe and model_path == DEFAULT_MODEL_PATH:
            model_path = DEFAULT_MOE_MODEL_PATH
        self.model_path = model_path
        self.prompt_numbers = prompt_numbers
        self.roi_output_size = roi_output_size
        self.freeze_llm = freeze_llm
        self.freeze_visual_encoder = freeze_visual_encoder
        # Whether the <ObjectN> ROI placeholder tokens are registered as
        # SPECIAL added tokens (special_tokens=True) or PLAIN added tokens
        # (special_tokens=False). Both keep the SAME token ids and embedding
        # rows, so mask/ROI-replay logic (which matches on the single token id)
        # is unaffected either way. Turning it off only changes tokenizer
        # metadata: the tokens are no longer flagged special, so e.g.
        # ``skip_special_tokens=True`` will NOT strip them and some pipelines
        # stop giving them special-case handling.
        self.add_special_tokens = add_special_tokens
        # Whether the <PromptN>/<NO_Prompt> region-reference tokens (which show up
        # in the ANSWER text) are added to the tokenizer as special tokens.
        #   True  -> single id each, vocab grows (vocab-extended student setup).
        #   False -> NOT added: native BPE splits them into base-Qwen subwords in
        #            the answer, so a native-vocab teacher's answer tokenization
        #            matches a naked Qwen student position-by-position.
        # Defaults to add_special_tokens for backward compatibility.
        if prompt_special_tokens is None:
            prompt_special_tokens = add_special_tokens
        self.prompt_special_tokens = prompt_special_tokens
        self.moe = moe

        kwargs = dict(model_kwargs or {})
        if torch_dtype is not None:
            # transformers>=5 prefers dtype, but torch_dtype is still accepted.
            kwargs.setdefault("dtype", torch_dtype)
        model_cls = Qwen3_5MoeForConditionalGeneration if moe else Qwen3_5ForConditionalGeneration
        patch_embed_cls = Qwen3_5MoeVisionPatchEmbed if moe else Qwen3_5VisionPatchEmbed
        if model_cls is None or patch_embed_cls is None:
            raise ImportError("Qwen3.5 MoE support requires transformers qwen3_5_moe classes.")
        if model_config is None:
            self.model = model_cls.from_pretrained(model_path, trust_remote_code=True, **kwargs)
        else:
            self.model = model_cls(model_config)
            if torch_dtype is not None:
                self.model.to(dtype=torch_dtype)
        self.config = self.model.config
        self.generation_config = getattr(self.model, "generation_config", None)

        self.mask_patch_embedding = patch_embed_cls(self.config.vision_config)
        for param in self.mask_patch_embedding.parameters():
            nn.init.zeros_(param)

        self.crop_tokens: List[str] = []
        self.crop_token_ids: List[int] = []

        if self.freeze_llm:
            self._language_model.requires_grad_(False)
        if self.freeze_visual_encoder:
            self.model.model.visual.requires_grad_(False)

    @property
    def device(self):
        return next(self.parameters()).device

    @property
    def dtype(self):
        return next(self.model.parameters()).dtype

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    @property
    def _language_model(self):
        return getattr(self.model.model, "language_model", self.model.model)

    def resize_token_embeddings(self, *args, **kwargs):
        return self.model.resize_token_embeddings(*args, **kwargs)

    def gradient_checkpointing_enable(self, *args, **kwargs):
        return self.model.gradient_checkpointing_enable(*args, **kwargs)

    def gradient_checkpointing_disable(self, *args, **kwargs):
        return self.model.gradient_checkpointing_disable(*args, **kwargs)

    def enable_input_require_grads(self):
        if hasattr(self.model, "enable_input_require_grads"):
            return self.model.enable_input_require_grads()

        def make_inputs_require_grad(_module, _input, output):
            output.requires_grad_(True)

        self.get_input_embeddings().register_forward_hook(make_inputs_require_grad)

    def prepare_tokenizer(self, tokenizer) -> None:
        visual_prompt_tokens = [f"<Prompt{i}>" for i in range(self.prompt_numbers)]
        visual_prompt_tokens.append("<NO_Prompt>")
        self.crop_tokens = [f"<Object{i}>" for i in range(self.prompt_numbers)]
        # Keep the add ORDER <Prompt0..N>, <NO_Prompt>, <Object0..N> so that, in
        # the special-token mode, the teacher's added ids match the vocab-extended
        # student's exactly. This order preserves existing checkpoint token IDs.
        #   * <PromptN>/<NO_Prompt> are added only when prompt_special_tokens is on
        #     (they appear in the answer text). Off -> native BPE splits them so a
        #     native-vocab teacher matches a naked Qwen student token-by-token.
        #   * <ObjectN> ROI placeholders are ALWAYS added (special flag follows
        #     add_special_tokens) because feature replay matches one id per ROI slot.
        if self.prompt_special_tokens:
            tokenizer.add_tokens(visual_prompt_tokens, special_tokens=True)
        tokenizer.add_tokens(self.crop_tokens, special_tokens=self.add_special_tokens)
        self.crop_token_ids = tokenizer.convert_tokens_to_ids(self.crop_tokens)
        self.resize_token_embeddings(len(tokenizer))

    def state_dict(self, *args, **kwargs):
        state_dict = super().state_dict(*args, **kwargs)
        to_return = OrderedDict()
        seen_storages = set()
        for key, value in state_dict.items():
            keep = (
                "embed" in key
                or "lm_head" in key
                or "output" in key
                or key.startswith("mask_patch_embedding.")
                or ((not self.freeze_visual_encoder) and ".visual." in key)
                or ((not self.freeze_llm) and (".language_model." in key or ".model.layers." in key))
            )
            if keep:
                storage_id = None
                if isinstance(value, torch.Tensor):
                    storage_id = (value.untyped_storage().data_ptr(), value.storage_offset(), tuple(value.shape))
                if storage_id is not None and storage_id in seen_storages:
                    continue
                if storage_id is not None:
                    seen_storages.add(storage_id)
                to_return[key] = value
        return to_return

    def _mask_embeds(self, global_mask_values: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if global_mask_values is None:
            return None
        mask_values = torch.round((global_mask_values + 1.0) / 2.0 * 255.0).long()
        mask_values = torch.clamp(mask_values, min=0, max=self.prompt_numbers)
        binary_mask = (mask_values != self.prompt_numbers).to(self.mask_patch_embedding.proj.weight.dtype)
        return self.mask_patch_embedding(binary_mask)

    def _zero_skip_mask_embeds(
        self,
        mask_embeds: Optional[torch.Tensor],
        image_grid_thw: Optional[torch.Tensor],
        has_mask: Optional[Sequence[bool]],
    ) -> Optional[torch.Tensor]:
        """Zero the per-patch mask embed rows that belong to skip (no-mask)
        images, so a mixed batch of region + skip samples shares one forward.

        ``mask_embeds`` is laid out patch-major, concatenated across all images
        in the batch (same order/length as ``pixel_values``). Each image i owns
        ``prod(image_grid_thw[i])`` consecutive patch rows. For images whose
        ``has_mask`` flag is False we set those rows to 0, which makes the
        patch_embed_hook add nothing -> a true plain-Qwen path for that image.
        """
        if mask_embeds is None or image_grid_thw is None or not has_mask:
            return mask_embeds
        if all(has_mask):
            return mask_embeds
        rows_per_image = [int(torch.prod(image_grid_thw[i]).item()) for i in range(image_grid_thw.shape[0])]
        if sum(rows_per_image) != mask_embeds.shape[0] or len(has_mask) != len(rows_per_image):
            # Layout mismatch: fall back to leaving embeds untouched rather than
            # corrupting the batch.
            return mask_embeds
        offset = 0
        for flag, n_rows in zip(has_mask, rows_per_image):
            if not flag:
                mask_embeds[offset:offset + n_rows] = 0
            offset += n_rows
        return mask_embeds

    def _get_image_features(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
        mask_embeds: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, ...]:
        """Run the native HF vision forward with GAR mask embeddings injected.

        Keeping this on the model's original get_image_features path matches the
        old gar_training plugin and avoids diverging from HF/ms-swift patches.
        """
        visual = self.model.model.visual
        pixel_values = pixel_values.type(visual.dtype)

        def patch_embed_hook(_module, _inputs, output):
            if mask_embeds is None:
                return output
            return output + mask_embeds.to(output.device, output.dtype)

        hook = visual.patch_embed.register_forward_hook(patch_embed_hook)
        try:
            vision_output = self.model.model.get_image_features(
                pixel_values,
                image_grid_thw,
                return_dict=True,
            )
        finally:
            hook.remove()
        return vision_output.pooler_output

    def _feature_replay(
        self,
        bbox: Sequence[float],
        image_features: torch.Tensor,
        image_grid_thw: torch.Tensor,
    ) -> torch.Tensor:
        if image_grid_thw.dim() == 2:
            _, grid_h, grid_w = [int(v) for v in image_grid_thw[0].tolist()]
        else:
            _, grid_h, grid_w = [int(v) for v in image_grid_thw.tolist()]
        merge = self._visual.spatial_merge_size
        feat_h, feat_w = grid_h // merge, grid_w // merge
        channels = image_features.shape[-1]
        feat = image_features.view(feat_h, feat_w, channels).permute(2, 0, 1).unsqueeze(0)

        x1, y1, x2, y2 = [float(v) for v in bbox]
        roi = torch.tensor(
            [0, x1 * feat_w, y1 * feat_h, x2 * feat_w, y2 * feat_h],
            dtype=torch.float32,
            device=feat.device,
        ).unsqueeze(0)
        roi_features = torchvision.ops.roi_align(
            input=feat.float(),
            boxes=roi,
            output_size=(self.roi_output_size, self.roi_output_size),
            spatial_scale=1.0,
            sampling_ratio=2,
            aligned=True,
        )
        return roi_features.permute(0, 2, 3, 1).reshape(-1, channels).to(image_features.dtype)

    @staticmethod
    def _placeholder_mask(
        input_ids: torch.Tensor,
        inputs_embeds: torch.Tensor,
        feature_embeds: torch.Tensor,
        token_id: int,
    ) -> torch.Tensor:
        mask = input_ids == token_id
        n_tokens = int(mask.sum().item())
        if n_tokens == 0:
            return torch.zeros_like(inputs_embeds, dtype=torch.bool)
        if n_tokens != feature_embeds.shape[0]:
            raise ValueError(
                f"Feature replay token mismatch for {token_id}: "
                f"{n_tokens} placeholder tokens vs {feature_embeds.shape[0]} ROI tokens"
            )
        return mask.unsqueeze(-1).expand_as(inputs_embeds)

    @property
    def _visual(self):
        return self.model.model.visual

    @property
    def _image_token_id(self):
        return self.config.image_token_id

    def prepare_visual_inputs(
        self, input_ids, inputs_embeds, pixel_values, image_grid_thw,
        global_mask_values=None, bboxes=None, sample_image_counts=None, has_mask=None,
        sample_lengths=None,
    ):
        """Shared GAR mask injection and ROI replay for HF and Megatron embeddings."""
        pixel_values = pixel_values.to(inputs_embeds.device)
        image_grid_thw = image_grid_thw.to(inputs_embeds.device)
        if global_mask_values is not None:
            global_mask_values = global_mask_values.to(inputs_embeds.device)

        mask_embeds = self._mask_embeds(global_mask_values)
        # In a mixed batch, zero out the mask embed rows of skip (no-mask)
        # images so they take the plain-Qwen path while masked images keep theirs.
        mask_embeds = self._zero_skip_mask_embeds(mask_embeds, image_grid_thw, has_mask)
        image_features_list = self._get_image_features(pixel_values, image_grid_thw, mask_embeds)
        image_features = torch.cat(image_features_list, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)

        image_mask = self._placeholder_mask(
            input_ids, inputs_embeds, image_features, self._image_token_id)
        inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_features)

        if sample_lengths is not None:
            if input_ids.shape[0] != 1 or sum(sample_lengths) != input_ids.shape[1]:
                raise ValueError("Packed GAR sample lengths must partition the token stream")
            sample_ids = input_ids[0].split(sample_lengths)
            sample_embeds = inputs_embeds[0].split(sample_lengths)
            batch_size = len(sample_lengths)
        else:
            sample_ids, sample_embeds = input_ids, inputs_embeds
            batch_size = int(input_ids.shape[0])
        if sample_image_counts is None:
            if len(image_features_list) != batch_size:
                raise ValueError(
                    "sample_image_counts is required when the number of images "
                    f"({len(image_features_list)}) does not match batch size ({batch_size})."
                )
            sample_image_counts = [1] * batch_size
        if len(sample_image_counts) != batch_size:
            raise ValueError(
                f"sample_image_counts length {len(sample_image_counts)} does not match batch size {batch_size}."
            )
        if sum(int(count) for count in sample_image_counts) != len(image_features_list):
            raise ValueError(
                f"sample_image_counts sums to {sum(int(count) for count in sample_image_counts)}, "
                f"but image feature count is {len(image_features_list)}."
            )

        replayed_embeds = []
        image_offset = 0
        sample_bboxes_list = bboxes or [{} for _ in range(batch_size)]
        for sample_idx, image_count in enumerate(sample_image_counts):
            image_count = int(image_count)
            sample_inputs_embeds = sample_embeds[sample_idx]
            sample_input_ids = sample_ids[sample_idx]
            sample_bboxes = sample_bboxes_list[sample_idx] if sample_idx < len(sample_bboxes_list) else {}

            if image_count > 0:
                # GAR data uses one source image per sample. Keep the offset
                # bookkeeping explicit so regular Qwen multimodal batching still works.
                source_image_features = image_features_list[image_offset]
                source_grid = image_grid_thw[image_offset]
                for token_id in self.crop_token_ids:
                    if token_id not in sample_input_ids:
                        continue
                    bbox = sample_bboxes.get(str(token_id))
                    if bbox is None:
                        continue
                    roi_features = self._feature_replay(bbox, source_image_features, source_grid)
                    roi_mask = self._placeholder_mask(sample_input_ids, sample_inputs_embeds, roi_features, token_id)
                    sample_inputs_embeds = sample_inputs_embeds.masked_scatter(
                        roi_mask,
                        roi_features.to(sample_inputs_embeds.device, sample_inputs_embeds.dtype),
                    )
            replayed_embeds.append(sample_inputs_embeds)
            image_offset += image_count
        inputs_embeds = (torch.cat(replayed_embeds, dim=0).unsqueeze(0) if sample_lengths is not None
                         else torch.stack(replayed_embeds, dim=0))

        return inputs_embeds

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        mm_token_type_ids: Optional[torch.IntTensor] = None,
        global_mask_values: Optional[torch.Tensor] = None,
        bboxes: Optional[List[Dict[str, torch.Tensor]]] = None,
        sample_image_counts: Optional[Sequence[int]] = None,
        has_mask: Optional[Sequence[bool]] = None,
        **kwargs,
    ):
        if pixel_values is None or image_grid_thw is None:
            return self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                labels=labels,
                mm_token_type_ids=mm_token_type_ids,
                **kwargs,
            )

        inputs_embeds = self.prepare_visual_inputs(
            input_ids, self.model.model.get_input_embeddings()(input_ids),
            pixel_values, image_grid_thw, global_mask_values, bboxes, sample_image_counts, has_mask)

        return self.model(
            input_ids=None,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            labels=labels,
            mm_token_type_ids=mm_token_type_ids,
            **kwargs,
        )


def build_model_from_env(**kwargs) -> Qwen35GARForTraining:
    prompt_special_env = os.environ.get("QWEN35_GAR_PROMPT_SPECIAL_TOKENS")
    prompt_special = None if prompt_special_env is None else (prompt_special_env == "1")
    return Qwen35GARForTraining(
        model_path=os.environ.get("QWEN35_GAR_MODEL_PATH", DEFAULT_MODEL_PATH),
        prompt_numbers=int(os.environ.get("QWEN35_GAR_PROMPT_NUMBERS", "5")),
        roi_output_size=int(os.environ.get("QWEN35_GAR_ROI_OUTPUT_SIZE", "16")),
        freeze_llm=os.environ.get("QWEN35_GAR_FREEZE_LLM", "0") == "1",
        freeze_visual_encoder=os.environ.get("QWEN35_GAR_FREEZE_VISUAL", "0") == "1",
        add_special_tokens=os.environ.get("QWEN35_GAR_ADD_SPECIAL_TOKENS", "0") == "1",
        prompt_special_tokens=prompt_special,
        moe=os.environ.get("QWEN35_GAR_MOE", "0") == "1",
        **kwargs,
    )

