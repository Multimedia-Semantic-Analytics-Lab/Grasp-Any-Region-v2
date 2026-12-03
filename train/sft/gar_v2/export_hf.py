"""Package a GAR-v2 Swift checkpoint for GARHF inference or the vLLM plugin.

A swift checkpoint holds the ``Qwen35GARForTraining`` state dict and the
tokenizer but no model config. This writes a small model directory with a
``GAR_Qwen35`` config (base Qwen3.5 config + GAR fields), the tokenizer and a
processor config whose pixel limits match training (``IMAGE_MAX_TOKEN_NUM``).
Weights (single-file or sharded safetensors) are copied by default into a
standalone directory that can be uploaded to Hugging Face without the source
checkpoint, base model or source repository. Only loading-essential files are
bundled; use the external ``inference/hf_inference.py`` client. Existing exports
can be upgraded with ``--code-only --output MODEL_DIR`` without touching weights
or tokenizers.

    python train/sft/gar_v2/export_hf.py \\
        ./output/gar/qwen35_gar_2b_all_data/v15-20260912-065316/checkpoint-37382
"""

import argparse
import json
import os
import shutil
from pathlib import Path

from safetensors import safe_open
from transformers import AutoTokenizer
from huggingface_hub import snapshot_download

HERE = Path(__file__).resolve().parent
SFT_ROOT = HERE.parent
REPO_ROOT = HERE.parents[2]
CONFIG_SRC = REPO_ROOT / "inference" / "vllm" / "vllm_gar_qwen35" / "configuration_gar_qwen35.py"
EMBED_KEY = "model.model.language_model.embed_tokens.weight"
COPY_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
RUNTIME_FILES = {
    "gar_model.py": SFT_ROOT / "model_code/gar_model.py",
    "processing_gar.py": SFT_ROOT / "model_code/processing_gar.py",
    "modeling_gar_qwen35.py": HERE / "modeling_gar_qwen35.py",
    "rope2d.py": HERE / "rope2d.py",
    "configuration_gar_qwen35.py": CONFIG_SRC,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", nargs="?", type=Path, help="swift checkpoint-* directory")
    parser.add_argument("--output", type=Path, default=None, help="default: outputs/hf/<run>_<version>_<ckpt>")
    parser.add_argument("--base-model", default=None, help="base Qwen3.5 dir (default: 'model' in args.json)")
    parser.add_argument("--prompt-numbers", type=int, default=int(os.environ.get("QWEN35_GAR_PROMPT_NUMBERS", 5)))
    parser.add_argument("--roi-output-size", type=int, default=int(os.environ.get("QWEN35_GAR_ROI_OUTPUT_SIZE", 16)))
    parser.add_argument("--image-max-token-num", type=int, default=int(os.environ.get("IMAGE_MAX_TOKEN_NUM", 4352)))
    parser.add_argument("--image-min-token-num", type=int, default=int(os.environ.get("IMAGE_MIN_TOKEN_NUM", 4)))
    parser.add_argument(
        "--nomask-fill",
        choices=("full", "empty", "skip"),
        default=os.environ.get("QWEN35_GAR_NOMASK_FILL", "full"),
        help="training QWEN35_GAR_NOMASK_FILL for mask-free images",
    )
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--copy-weights", dest="copy_weights", action="store_true", default=True,
                         help="copy all weights (default; portable HF package)")
    weights.add_argument("--symlink-weights", dest="copy_weights", action="store_false",
                         help="local use only; package will depend on the source checkpoint")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--code-only", action="store_true", help="update runtime code in --output; leave weights/tokenizer unchanged")
    return parser.parse_args()


def default_output(checkpoint: Path) -> Path:
    version = checkpoint.parent.name.split("-")[0]
    return REPO_ROOT / "outputs" / "hf" / f"{checkpoint.parent.parent.name}_{version}_{checkpoint.name}"


def base_model_path(checkpoint: Path, override: str | None) -> Path:
    if override:
        return Path(override)
    for args_file in (checkpoint / "args.json", checkpoint.parent / "args.json"):
        if args_file.exists():
            model = json.loads(args_file.read_text()).get("model")
            if model:
                return Path(model)
    raise ValueError("Cannot find the base model; pass --base-model.")


def inspect_weights(checkpoint: Path):
    """Validate shard membership without materializing checkpoint tensors."""
    index_path = checkpoint / "model.safetensors.index.json"
    weight_map = None
    if index_path.exists():
        weight_map = json.loads(index_path.read_text())["weight_map"]
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError("Empty or invalid safetensors weight_map")
        names = sorted(set(weight_map.values()))
    else:
        names = ["model.safetensors"]
    actual, vocab_size = {}, None
    for name in names:
        if not isinstance(name, str) or Path(name).name != name or not name.endswith('.safetensors'):
            raise ValueError(f"Unsafe weight shard name: {name!r}")
        path = checkpoint / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing full model weights: {path}. Merge LoRA adapters before exporting.")
        with safe_open(str(path), "pt") as handle:
            for key in handle.keys():
                if key in actual:
                    raise ValueError(f"Duplicate tensor in weight shards: {key}")
                actual[key] = name
                if key == EMBED_KEY:
                    vocab_size = handle.get_slice(key).get_shape()[0]
    if weight_map is not None and weight_map != actual:
        raise ValueError("Safetensors index does not match shard contents")
    if vocab_size is None or "mask_patch_embedding.proj.weight" not in actual:
        raise ValueError(f"{checkpoint} is not a native Qwen35GARForTraining checkpoint")
    return names, vocab_size


def bundle_runtime(output: Path) -> None:
    config_path = output / "config.json"
    config = json.loads(config_path.read_text())
    if config.get("model_type") != "GAR_Qwen35" or "mllm_config" not in config:
        raise ValueError(f"Not an exported GAR-v2 package: {output}")
    code = {name: source.read_text() for name, source in RUNTIME_FILES.items()}
    for name, text in code.items():
        compile(text, name, "exec")
        if "from train." in text or "from inference" in text or "sys.path.insert" in text:
            raise ValueError(f"Repository dependency in exported {name}")
    for name, text in code.items():
        (output / name).write_text(text)
    config["gar_runtime"] = "gar_model.GARModel"
    config["gar_runtime_version"] = 1
    config_path.write_text(json.dumps(config, indent=2) + "\n")


def main() -> None:
    args = parse_args()
    if args.code_only:
        if args.output is None:
            raise ValueError("--code-only requires --output")
        bundle_runtime(args.output.resolve())
        print(f"[convert] updated bundled code only: {args.output.resolve()}")
        return
    if args.checkpoint is None:
        raise ValueError("checkpoint is required unless --code-only is used")
    checkpoint = args.checkpoint.resolve()
    output = (args.output or default_output(checkpoint)).resolve()
    if output == checkpoint or output in checkpoint.parents or checkpoint in output.parents:
        raise ValueError("Output must be separate from the source checkpoint directory")
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"{output} exists; pass --overwrite")
    weight_names, vocab_size = inspect_weights(checkpoint)

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True, fix_mistral_regex=False)
    object_tokens = [f"<Object{i}>" for i in range(args.prompt_numbers)]
    crop_token_ids = tokenizer.convert_tokens_to_ids(object_tokens)
    for token, token_id in zip(object_tokens, crop_token_ids):
        if token_id is None or token_id == tokenizer.unk_token_id or tokenizer.encode(token, add_special_tokens=False) != [token_id]:
            raise ValueError(f"{token} is not a single added token in the checkpoint tokenizer.")
    if len(tokenizer) != vocab_size:
        raise ValueError(f"tokenizer has {len(tokenizer)} tokens but embed_tokens has {vocab_size} rows.")

    base = base_model_path(checkpoint, args.base_model)
    if not base.is_dir():
        base = Path(snapshot_download(str(base), allow_patterns=['config.json']))
    mllm_config = json.loads((base / "config.json").read_text())
    mllm_config["text_config"]["vocab_size"] = vocab_size
    mllm_config.pop("transformers_version", None)

    factor = 32 * 32
    config = {
        "architectures": ["GARQwen35Model"],
        "auto_map": {"AutoConfig": "configuration_gar_qwen35.GARQwen35Config"},
        "model_type": "GAR_Qwen35",
        "dtype": "bfloat16",
        "crop_token_ids": crop_token_ids,
        "prompt_numbers": args.prompt_numbers,
        "roi_output_size": args.roi_output_size,
        "feature_replay_mode": "image",
        "max_frames": 1,
        "image_resample": "pil_bicubic",
        "mask_resample": "bicubic",
        "nomask_fill": args.nomask_fill,
        "mllm_config": mllm_config,
    }
    for name in (*COPY_FILES, "processor_config.json"):
        if not (checkpoint / name).is_file():
            raise FileNotFoundError(checkpoint / name)
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(json.dumps(config, indent=2))
    shutil.copy2(CONFIG_SRC, output / CONFIG_SRC.name)
    for name in COPY_FILES:
        shutil.copy2(checkpoint / name, output / name)

    size = {
        "shortest_edge": args.image_min_token_num * factor,
        "longest_edge": args.image_max_token_num * factor,
    }
    processor = json.loads((checkpoint / "processor_config.json").read_text())
    processor.setdefault("image_processor", {})["size"] = size
    (output / "processor_config.json").write_text(json.dumps(processor, indent=2))

    # Remove only stale weights during explicit overwrite (e.g. shards -> single file).
    retained = set(weight_names)
    if (checkpoint / "model.safetensors.index.json").exists():
        retained.add("model.safetensors.index.json")
    for stale in [*output.glob("*.safetensors"), output / "model.safetensors.index.json"]:
        if stale.name not in retained:
            stale.unlink(missing_ok=True)
    for name in weight_names:
        target = output / name
        if target.exists() or target.is_symlink():
            target.unlink()
        if args.copy_weights:
            shutil.copy2(checkpoint / name, target)
        else:
            target.symlink_to(checkpoint / name)
    if "model.safetensors.index.json" in retained:
        shutil.copy2(checkpoint / "model.safetensors.index.json", output / "model.safetensors.index.json")

    bundle_runtime(output)
    print(f"[convert] wrote {output}")
    print(f"[convert] crop_token_ids={crop_token_ids} vocab_size={vocab_size} image_pixels={size}")


if __name__ == "__main__":
    main()
