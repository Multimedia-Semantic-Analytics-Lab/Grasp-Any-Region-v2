"""GAR vision adapter and sample-boundary-aware collation for Megatron-SWIFT."""
import os
import torch
from transformers import AutoTokenizer
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionPatchEmbed

from mcore_bridge.model import get_model_meta
from mcore_bridge.model.register import ModelMeta, register_model
from mcore_bridge.model.mm_gpts.qwen3_5 import Qwen3_5Vit
from modeling_gar_qwen35 import Qwen35GARForTraining
from collator import qwen35_gar_collate
from plugin import Qwen35GARModelLoader, Qwen35GARTemplate

# MCore 0.16's compiled gated-norm wrapper cannot trace TE 2.12's version
# parser under torch 2.8. Keep the same TE RMSNorm and arithmetic in eager mode.
from megatron.core.ssm.gated_delta_net import GatedDeltaNet as CoreGatedDeltaNet
_gated_norm = CoreGatedDeltaNet._apply_gated_norm
if hasattr(_gated_norm, '_torchdynamo_orig_callable'):
    CoreGatedDeltaNet._apply_gated_norm = torch.compiler.disable(_gated_norm._torchdynamo_orig_callable)


def register_tokens(tokenizer):
    n = int(os.environ.get('QWEN35_GAR_PROMPT_NUMBERS', '5'))
    special = os.environ.get('QWEN35_GAR_ADD_SPECIAL_TOKENS', '0') == '1'
    prompt_special = os.environ.get('QWEN35_GAR_PROMPT_SPECIAL_TOKENS', str(int(special))) == '1'
    if prompt_special:
        tokenizer.add_tokens([f'<Prompt{i}>' for i in range(n)] + ['<NO_Prompt>'], special_tokens=True)
    tokens = [f'<Object{i}>' for i in range(n)]
    tokenizer.add_tokens(tokens, special_tokens=special)
    return tokenizer.convert_tokens_to_ids(tokens)


class GARVision(Qwen3_5Vit):
    # Native HF vision weights map directly. The new mask projection starts at zero.
    # Megatron checkpoints include it as a regular registered child module.
    module_mapping = {'model.visual': 'visual', 'mask_patch_embedding': 'mask_patch_embedding'}
    _vision_tower = ['visual']
    _aligner = ['visual.merger', 'mask_patch_embedding']
    _mask_embeds = Qwen35GARForTraining._mask_embeds
    _zero_skip_mask_embeds = Qwen35GARForTraining._zero_skip_mask_embeds
    _feature_replay = Qwen35GARForTraining._feature_replay
    _placeholder_mask = staticmethod(Qwen35GARForTraining._placeholder_mask)
    prepare_visual_inputs = Qwen35GARForTraining.prepare_visual_inputs

    @property
    def _visual(self):
        return self.visual

    @property
    def _image_token_id(self):
        return self.hf_config.image_token_id

    def prepare_model(self, hf_config):
        super().prepare_model(hf_config)
        self.prompt_numbers = int(os.environ.get('QWEN35_GAR_PROMPT_NUMBERS', '5'))
        self.roi_output_size = int(os.environ.get('QWEN35_GAR_ROI_OUTPUT_SIZE', '16'))
        self.mask_patch_embedding = Qwen3_5VisionPatchEmbed(hf_config.vision_config)
        torch.nn.init.zeros_(self.mask_patch_embedding.proj.weight)
        self.mask_patch_embedding.to(dtype=self.config.params_dtype)
        tokenizer = AutoTokenizer.from_pretrained(os.environ['QWEN35_GAR_MODEL_PATH'])
        self.crop_token_ids = register_tokens(tokenizer)

    def _get_image_features(self, pixel_values, image_grid_thw, mask_embeds):
        def inject(_module, _inputs, output):
            return output if mask_embeds is None else output + mask_embeds.to(output.device, output.dtype)
        hook = self.visual.patch_embed.register_forward_hook(inject)
        try:
            result = self.visual(pixel_values.to(self.visual.dtype), grid_thw=image_grid_thw, return_dict=True)
        finally:
            hook.remove()
        sizes = (image_grid_thw.prod(-1) // self.visual.spatial_merge_size**2).tolist()
        return result.pooler_output.split(sizes)

    def get_inputs_embeds(self, inputs_embeds, **kwargs):
        if kwargs.get('pixel_values') is None:
            raise ValueError('This GAR Megatron adapter requires image samples')
        keys = ['input_ids', 'pixel_values', 'image_grid_thw', 'global_mask_values', 'bboxes',
                'sample_image_counts', 'has_mask', 'sample_lengths']
        return self.prepare_visual_inputs(inputs_embeds=inputs_embeds, **{k:kwargs.get(k) for k in keys})


native = get_model_meta('qwen3_5')


class GARBridge(native.bridge_cls):
    def _split_tp(self, hf_weight, tp_dim, is_expert, is_embedding):
        # GAR's existing HF loader resizes 248320 base rows to len(tokenizer)=248083.
        # Bridge 1.5 pads expanded vocabularies but does not trim on HF import.
        if is_embedding and hf_weight.shape[0] > self.config.padded_vocab_size:
            hf_weight = hf_weight[:self.config.padded_vocab_size]
        return super()._split_tp(hf_weight, tp_dim, is_expert, is_embedding)

    def _set_module(self, mg_module, hf_state_dict, hf_prefix, to_mcore):
        if (to_mcore and hf_prefix.endswith('mask_patch_embedding.')
                and not any(k.startswith(hf_prefix) for k in hf_state_dict)):
            # Base Qwen has no mask projection. GAR initializes this new branch at zero.
            return {}
        return super()._set_module(mg_module, hf_state_dict, hf_prefix, to_mcore)


register_model(ModelMeta('qwen35_gar', ['qwen35_gar'], bridge_cls=GARBridge,
                         visual_cls=GARVision, loader=native.loader))

# Megatron loads a processor without instantiating the HF model. Register ROI tokens here.
_get_processor = Qwen35GARModelLoader.get_processor
def get_processor(self, model_dir, config):
    processor = _get_processor(self, model_dir, config)
    register_tokens(processor.tokenizer)
    return processor
Qwen35GARModelLoader.get_processor = get_processor
# Dataset rows are already encoded; a dummy HF model is unnecessary here.
Qwen35GARTemplate.use_model = False


def megatron_collate(self, batch, *, padding_to=None):
    if not self.use_megatron:
        return qwen35_gar_collate(batch)
    if self.sequence_parallel_size != 1:
        raise ValueError('GAR adapter currently requires context parallel size 1')
    result = qwen35_gar_collate(batch)
    lengths = [int(x['input_ids'].numel()) for x in batch]
    if self.padding_free:
        # Position ids reset per sample for both full attention and GDN convolution/state.
        # ROI ownership uses the explicit lengths; it never crosses sample boundaries.
        for key in ['input_ids', 'labels', 'mm_token_type_ids']:
            result[key] = torch.cat([x[key].reshape(-1) for x in batch]).unsqueeze(0)
        result['position_ids'] = torch.cat([x['position_ids'] for x in batch], dim=-1)
        result['text_position_ids'] = torch.cat([torch.arange(n) for n in lengths]).unsqueeze(0)
        result['attention_mask'] = None
        result['sample_lengths'] = lengths
        if any(int(x['labels'].reshape(-1)[0]) != -100 for x in batch):
            raise ValueError('Packed samples must mask their first label to prevent cross-sample targets')
    else:
        # Causal attention on right-padded samples cannot see the padded suffix.
        # GDN's padded suffix is unsupervised and starts from an independent batch state.
        result['attention_mask'] = None
    result['seq_lens'] = lengths
    return result

Qwen35GARTemplate._data_collator = megatron_collate
