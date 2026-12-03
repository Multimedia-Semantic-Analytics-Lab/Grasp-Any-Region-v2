import copy

from transformers import Qwen3_5Config
from transformers.configuration_utils import PretrainedConfig


class GARQwen35Config(PretrainedConfig):
    model_type = "GAR_Qwen35"
    is_composition = True

    def __init__(
        self,
        mllm_config=None,
        prompt_numbers=5,
        crop_token_ids=None,
        max_frames=1,
        roi_output_size=16,
        feature_replay_mode="image",
        **kwargs,
    ):
        super().__init__(**kwargs)
        if isinstance(mllm_config, dict) or mllm_config is None:
            mllm_config = Qwen3_5Config(**(mllm_config or {}))
        self.mllm_config = mllm_config
        self.prompt_numbers = prompt_numbers
        self.crop_token_ids = crop_token_ids or []
        self.max_frames = max_frames
        self.roi_output_size = roi_output_size
        self.feature_replay_mode = feature_replay_mode
        assert feature_replay_mode in ["image", "video"]

    def to_dict(self):
        output = copy.deepcopy(self.__dict__)
        output["mllm_config"] = self.mllm_config.to_dict()
        output["model_type"] = self.__class__.model_type
        return output
