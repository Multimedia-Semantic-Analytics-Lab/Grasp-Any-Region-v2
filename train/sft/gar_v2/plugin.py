import os
import sys
from typing import Any, Optional

import numpy as np
import torch

PLUGIN_DIR = os.path.dirname(os.path.abspath(__file__))
if PLUGIN_DIR not in sys.path:
    sys.path.insert(0, PLUGIN_DIR)

from swift.dataset import DatasetMeta, register_dataset
from swift.dataset.dataset_meta import BaseDatasetLoader
from swift.model import Model, ModelGroup, ModelMeta, register_model
from swift.model.register import ModelLoader
from swift.template import register_template
from swift.template.templates.qwen import Qwen3_5Template, QwenTemplateMeta

from collator import qwen35_gar_collate
from dataset import build_dataset_from_env
from modeling_gar_qwen35 import DEFAULT_MODEL_PATH, DEFAULT_MOE_MODEL_PATH, Qwen35GARForTraining


MODEL_TYPE = "qwen35_gar"
MOE_MODEL_TYPE = "gar-qwen35-moe"
TEMPLATE_TYPE = "qwen35_gar"
DATASET_NAME = "qwen35-gar"


class _GARDatasetWrapper:
    """Minimal Dataset API surface expected by ms-swift's dataset pipeline."""

    def __init__(self, dataset, index_map=None):
        self._dataset = dataset
        self._index_map = index_map

    def __len__(self):
        return len(self._index_map) if self._index_map is not None else len(self._dataset)

    def __getitem__(self, idx):
        if isinstance(idx, str):
            raise KeyError(idx)
        idx = int(idx)
        if self._index_map is not None:
            idx = self._index_map[idx]
        return self._dataset[idx]

    def select(self, indices):
        indices = [int(i) for i in indices]
        if self._index_map is not None:
            indices = [self._index_map[i] for i in indices]
        return _GARDatasetWrapper(self._dataset, indices)

    def shuffle(self, seed=None, buffer_size=None, **kwargs):
        rng = np.random.RandomState(seed)
        perm = rng.permutation(len(self)).tolist()
        if self._index_map is not None:
            indices = [self._index_map[i] for i in perm]
        else:
            indices = perm
        return _GARDatasetWrapper(self._dataset, indices)

    def add_column(self, name, column):
        return self

    def map(self, *args, **kwargs):
        return self

    @property
    def column_names(self):
        return []


class Qwen35GARDatasetLoader(BaseDatasetLoader):
    def __init__(self, *args, **kwargs):
        pass

    def load(self, dataset_syntax=None, dataset_meta=None, *, use_hf: Optional[bool] = None):
        return _GARDatasetWrapper(build_dataset_from_env())


class Qwen35GARTemplate(Qwen3_5Template):
    """The GAR dataset already returns fully encoded tensors."""

    def encode(self, inputs, return_template_inputs: bool = False, return_length: bool = False):
        data = dict(inputs)
        data.pop("dataset", None)
        if return_length:
            input_ids = data["input_ids"]
            if isinstance(input_ids, torch.Tensor):
                length = int(input_ids.numel() if input_ids.ndim == 1 else input_ids.shape[-1])
            else:
                length = len(input_ids)
            data["length"] = length
            data["lengths"] = [length]
        return data

    def print_inputs(self, inputs):
        inputs = dict(inputs)
        for key in ("input_ids", "labels"):
            value = inputs.get(key)
            if isinstance(value, torch.Tensor) and value.ndim == 2 and value.shape[0] == 1:
                inputs[key] = value.squeeze(0)
        return super().print_inputs(inputs)

    def _data_collator(self, batch, *, padding_to: Optional[int] = None):
        return qwen35_gar_collate(batch)

    def _post_encode(self, model, inputs):
        return inputs


class Qwen35GARModelLoader(ModelLoader):
    default_trust_remote_code = True
    moe = False

    def get_model(self, model_dir, config, processor, model_kwargs):
        prompt_special_env = os.environ.get("QWEN35_GAR_PROMPT_SPECIAL_TOKENS")
        prompt_special = None if prompt_special_env is None else (prompt_special_env == "1")
        model = Qwen35GARForTraining(
            model_path=model_dir,
            prompt_numbers=int(os.environ.get("QWEN35_GAR_PROMPT_NUMBERS", "5")),
            roi_output_size=int(os.environ.get("QWEN35_GAR_ROI_OUTPUT_SIZE", "16")),
            freeze_llm=os.environ.get("QWEN35_GAR_FREEZE_LLM", "0") == "1",
            freeze_visual_encoder=os.environ.get("QWEN35_GAR_FREEZE_VISUAL", "0") == "1",
            add_special_tokens=os.environ.get("QWEN35_GAR_ADD_SPECIAL_TOKENS", "0") == "1",
            prompt_special_tokens=prompt_special,
            torch_dtype=self.torch_dtype,
            model_kwargs=model_kwargs,
            moe=self.moe,
        )
        model.prepare_tokenizer(processor.tokenizer)
        return model


class Qwen35GARMoeModelLoader(Qwen35GARModelLoader):
    moe = True


def _patch_swift_collator():
    from swift.trainers.mixin import SwiftMixin

    if getattr(SwiftMixin, "_qwen35_gar_collator_patch", False):
        return

    origin_get_data_collator = SwiftMixin._get_data_collator

    def _get_data_collator(self, args, template):
        model_meta = getattr(getattr(self, "model", None), "model_meta", None)
        model_type = getattr(model_meta, "model_type", None)
        if model_type in {MODEL_TYPE, MOE_MODEL_TYPE} or getattr(args, "model_type", None) in {MODEL_TYPE, MOE_MODEL_TYPE}:
            return qwen35_gar_collate
        return origin_get_data_collator(self, args, template)

    SwiftMixin._get_data_collator = _get_data_collator
    SwiftMixin._qwen35_gar_collator_patch = True


register_model(
    ModelMeta(
        MODEL_TYPE,
        [ModelGroup([Model(model_path=DEFAULT_MODEL_PATH)])],
        loader=Qwen35GARModelLoader,
        template=TEMPLATE_TYPE,
        model_arch="qwen3_vl",
        architectures=["Qwen3_5ForConditionalGeneration"],
        is_multimodal=True,
        tags=["gar", "qwen3.5", "image"],
    ),
    exist_ok=True,
)

register_model(
    ModelMeta(
        MOE_MODEL_TYPE,
        [ModelGroup([Model(model_path=DEFAULT_MOE_MODEL_PATH)])],
        loader=Qwen35GARMoeModelLoader,
        template=TEMPLATE_TYPE,
        model_arch="qwen3_vl",
        architectures=["Qwen3_5MoeForConditionalGeneration"],
        is_multimodal=True,
        tags=["gar", "qwen3.5", "moe", "image"],
    ),
    exist_ok=True,
)

register_template(
    QwenTemplateMeta(
        TEMPLATE_TYPE,
        template_cls=Qwen35GARTemplate,
        default_system=None,
        thinking_prefix="<think>\n",
        non_thinking_prefix="<think>\n\n</think>\n\n",
        agent_template="qwen3_5",
        is_thinking=True,
    ),
    exist_ok=True,
)

register_dataset(
    DatasetMeta(
        dataset_name=DATASET_NAME,
        ms_dataset_id=DATASET_NAME,
        hf_dataset_id=DATASET_NAME,
        loader=Qwen35GARDatasetLoader,
        tags=["gar", "image"],
        help="Image-only GAR dataset configured by QWEN35_GAR_PANO_JSONS.",
    ),
    exist_ok=True,
)

_patch_swift_collator()

