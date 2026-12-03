"""Standalone GAR client: load all model code from a local directory or HF repo.

Only this script, the model package and public Python dependencies are needed.
Loading a model executes Python code from that package; use a trusted source.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import warnings

import numpy as np
from PIL import Image
from huggingface_hub import snapshot_download
from transformers.dynamic_module_utils import get_class_from_dynamic_module


def resolve_model_path(model_path, *, revision=None, cache_dir=None, local_files_only=False):
    path = Path(model_path).expanduser()
    if path.is_dir():
        return path.resolve()
    if isinstance(model_path, os.PathLike) or path.exists() or str(model_path).startswith(("/", ".", "~")):
        raise FileNotFoundError(f"Model directory does not exist: {path}")
    return Path(snapshot_download(
        str(model_path), revision=revision, cache_dir=cache_dir, local_files_only=local_files_only,
        allow_patterns=["*.json", "*.jinja", "*.safetensors", "*.py", "*.model", "*.txt"],
    ))


def load_runtime_class(path):
    """Import the package's declared runtime, never a repository-side fallback."""
    config_path = Path(path) / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing {config_path}; a self-contained GAR export is required.")
    reference = json.loads(config_path.read_text()).get("gar_runtime", "")
    if not re.fullmatch(r"[A-Za-z_]\w*\.[A-Za-z_]\w*", reference):
        raise ValueError("config.json must declare gar_runtime as module.Class inside the model package. "
                         "Re-export or upgrade the package with train/sft/gar_v2/export_hf.py --code-only.")
    module = Path(path) / (reference.split(".")[0] + ".py")
    if not module.is_file():
        raise FileNotFoundError(f"Missing bundled model code: {module}")
    return get_class_from_dynamic_module(reference, str(path), local_files_only=True)


class GARHF:
    """Compatibility facade for the runtime shipped in the model directory."""

    @classmethod
    def from_pretrained(cls, model_path, **kwargs):
        return cls(model_path, **kwargs)

    def __init__(self, model_path, *, base_model=None, device="cuda:0", image_tokens=4352,
                 revision=None, cache_dir=None, local_files_only=False, trust_remote_code=True):
        if not trust_remote_code:
            raise ValueError("GAR requires executing its packaged Python code; set trust_remote_code=True.")
        if base_model is not None:
            warnings.warn("base_model is ignored: self-contained GAR packages include the base config.",
                          DeprecationWarning, stacklevel=2)
        path = resolve_model_path(model_path, revision=revision, cache_dir=cache_dir,
                                  local_files_only=local_files_only)
        runtime_class = load_runtime_class(path)
        self._runtime = runtime_class.from_pretrained(path, device=device, image_tokens=image_tokens)

    def __getattr__(self, name):
        return getattr(self._runtime, name)

    def generate(self, image, masks, prompt, max_new_tokens=512, *, single_region=False):
        return self._runtime.generate(image, masks, prompt, max_new_tokens, single_region=single_region)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True, help="Self-contained local directory or HF repo ID")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--masks", type=Path, nargs="+", required=True,
                        help="Binary masks ordered as <Prompt0>, <Prompt1>, ...; foreground is nonzero")
    parser.add_argument("--prompt", default="Describe <Prompt0> in detail.")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--image-tokens", type=int, default=4352)
    parser.add_argument("--revision", help="HF revision (branch, tag, or commit)")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--local-files-only", action="store_true", help="Never download files")
    args = parser.parse_args()
    with Image.open(args.image) as source:
        image = source.convert("RGB")
    masks = []
    for path in args.masks:
        with Image.open(path) as source:
            mask = source.convert("L")
            if mask.size != image.size:
                mask = mask.resize(image.size, Image.Resampling.NEAREST)
            masks.append((np.asarray(mask) > 0).astype(np.uint8))
    model = GARHF.from_pretrained(args.model_path, device=args.device, image_tokens=args.image_tokens,
                                  revision=args.revision, cache_dir=args.cache_dir,
                                  local_files_only=args.local_files_only)
    print(model.generate(image, masks, args.prompt, args.max_new_tokens))


if __name__ == "__main__":
    main()
