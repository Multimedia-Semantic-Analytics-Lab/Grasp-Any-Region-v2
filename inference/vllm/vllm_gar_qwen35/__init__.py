_ORIG_GET_HF_TEXT_CONFIG = None


def _patch_gar_text_config() -> None:
    global _ORIG_GET_HF_TEXT_CONFIG
    if _ORIG_GET_HF_TEXT_CONFIG is not None:
        return

    import vllm.config.model as model_config_module
    import vllm.transformers_utils.config as hf_config_module

    _ORIG_GET_HF_TEXT_CONFIG = hf_config_module.get_hf_text_config

    def patched_get_hf_text_config(config):
        if getattr(config, "model_type", None) == "GAR_Qwen35" and hasattr(
            config, "mllm_config"
        ):
            return config.mllm_config.text_config
        return _ORIG_GET_HF_TEXT_CONFIG(config)

    hf_config_module.get_hf_text_config = patched_get_hf_text_config
    model_config_module.get_hf_text_config = patched_get_hf_text_config


def register() -> None:
    from vllm import ModelRegistry

    _patch_gar_text_config()

    if "GARQwen35Model" not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model(
            "GARQwen35Model",
            "vllm_gar_qwen35.gar_qwen35:GARQwen35Model",
        )
