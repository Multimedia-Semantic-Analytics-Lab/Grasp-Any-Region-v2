"""Opt-in selective LM head for plain GAR SFT; load after plugin/plugin.py."""
from functools import wraps

import torch.nn as nn

from modeling_gar_qwen35 import Qwen35GARForTraining
from selective_loss import selective_causal_lm_loss
from swift.callbacks import TrainerCallback, callbacks_map
from swift.metrics import compute_acc
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5CausalLMOutputWithPast

original_init = Qwen35GARForTraining.__init__


@wraps(original_init)
def init_selective_loss(self, *args, **kwargs):
    original_init(self, *args, **kwargs)
    if self.moe:
        raise ValueError('Selective GAR output currently supports dense Qwen3.5 only.')
    if not isinstance(self.model.lm_head, nn.Linear) or self.model.lm_head.bias is not None:
        raise ValueError('Selective output requires an unquantized, bias-free linear LM head.')
    original_forward = self.model.forward

    @wraps(original_forward)
    def forward(input_ids=None, labels=None, **kwargs):
        # Generation/evaluation retain the native output contract.
        if not self.training or labels is None:
            return original_forward(input_ids=input_ids, labels=labels, **kwargs)
        keep = kwargs.pop('logits_to_keep', 0)
        if not isinstance(keep, int) or keep != 0:
            raise ValueError('Selective loss requires use_logits_to_keep: false.')
        if kwargs.pop('return_dict', True) is False:
            raise ValueError('Selective SFT loss requires return_dict=True.')
        outputs = self.model.model(input_ids=input_ids, return_dict=True, **kwargs)
        loss, predictions = selective_causal_lm_loss(outputs[0], self.model.lm_head.weight, labels)
        result = Qwen3_5CausalLMOutputWithPast(loss=loss, logits=None,
            past_key_values=outputs.past_key_values, hidden_states=outputs.hidden_states,
            attentions=outputs.attentions, rope_deltas=outputs.rope_deltas)
        result['predicted_tokens'] = predictions
        return result

    self.model.forward = forward


Qwen35GARForTraining.__init__ = init_selective_loss


class SelectiveAccuracyCallback(TrainerCallback):
    def on_train_begin(self, args, state, control, **kwargs):
        # GAR adds an extra `model` wrapper, so Swift's standard qwen3_vl
        # model.visual path does not address this vision tower.
        visual = self.trainer.model.model.model.visual
        if args.vit_gradient_checkpointing:
            visual.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs=args.gradient_checkpointing_kwargs)
        else:
            visual.gradient_checkpointing_disable()

    def __init__(self, args, trainer):
        super().__init__(args, trainer)
        if (args.tuner_type != 'full' or args.label_smoothing_factor or args.loss_type or trainer.template.sequence_parallel_size != 1
                or args.use_logits_to_keep or args.enable_dft_loss or args.enable_channel_loss):
            raise ValueError('Selective loss supports plain SFT CE with untrimmed labels only.')
        original = trainer.compute_loss

        def compute_loss(model, inputs, return_outputs=False, num_items_in_batch=None):
            if inputs.get('loss_scale') is not None:
                raise ValueError('Selective loss does not support per-token loss_scale.')
            labels = inputs.get('labels')
            loss, outputs = original(model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch)
            preds = getattr(outputs, 'predicted_tokens', None)
            if outputs.logits is None and preds is not None and labels is not None:
                metrics = compute_acc(preds, labels, acc_strategy=args.acc_strategy, is_encoder_decoder=False)
                mode = 'train' if model.training else 'eval'
                for key, value in metrics.items():
                    trainer.custom_metrics[mode][key].update(value)
            return (loss, outputs) if return_outputs else loss

        trainer.compute_loss = compute_loss


callbacks_map['gar_selective_accuracy'] = SelectiveAccuracyCallback
