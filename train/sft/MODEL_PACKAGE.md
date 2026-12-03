# GAR-v2 Model Package Contents

This describes the current standalone GAR client with Transformers 5.17, not
generic Transformers AutoModel or every possible export format. Public Python
dependencies must be installed separately; `requirements.txt` is not a model file.

## Required In The Model Directory

```text
config.json
configuration_gar_qwen35.py
gar_model.py
modeling_gar_qwen35.py
processing_gar.py
rope2d.py
model.safetensors
tokenizer.json
tokenizer_config.json
processor_config.json
chat_template.jinja
```

- `config.json` includes `mllm_config`, GAR settings and `gar_runtime`.
- `configuration_gar_qwen35.py` is referenced by `auto_map`; processor/tokenizer loading uses it.
- `gar_model.py` is the runtime entrypoint and imports the model and region preprocessing code.
- `modeling_gar_qwen35.py`, `processing_gar.py` and `rope2d.py` implement mask injection, RoI replay and position IDs.
- Weights may instead be all referenced safetensors shards plus `model.safetensors.index.json`.
- Tokenizer files preserve token IDs. `chat_template.jinja` preserves the non-thinking prompt protocol.
- `processor_config.json` contains the image and video processor settings in these packages.

## Omitted From Minimal Packages

- `generation_config.json`: retains saved EOS and generation settings. The runtime can reconstruct defaults if absent.
- `preprocessor_config.json`: legacy compatibility copy. Transformers 5.17 can use the nested image settings in `processor_config.json` without it.
- `hf_inference.py`: the client script is needed to run inference, but it can live anywhere, outside the model directory.
- `README.md`: model card and usage documentation.
- `gar_conversion.json`: original checkpoint provenance, not read by the runtime.
- `gar_runtime.json`: legacy code checksum audit, not read by the runtime.
- Dependency declarations: maintained in the repository's `pyproject.toml`, not repeated in each model package.

The three GAR-v2 packages retain only the required files listed above. The exporter
does not generate these extras. Historical verification records remain outside the
model directories in `outputs/hf/verification`; new checks also write there.
The current loader reconstructs generation defaults and uses the nested image
settings in `processor_config.json` with Transformers 5.17.

The runtime imports code only from the selected model package. External dependency
installation does not introduce a runtime dependency on the source repository.

Export-only templates live in `train/sft/model_code/`. The exporter bundles them
with the native GAR modeling and RoPE code. Already exported models do not need
this template directory or any training code at inference time.

Export ms-swift full checkpoints with `train/sft/gar_v2/export_hf.py CHECKPOINT
--output MODEL_DIR --base-model BASE_MODEL`. The base model may be a local directory
or HF repo ID; it supplies configuration only. Weights and tokenizer IDs are not
rewritten. Indexed safetensors shards are supported, and weights are copied by
default. LoRA-only adapters must first be merged into full GAR weights.
