#!/usr/bin/env python3
"""Export a GAR-Qwen3.5 swift checkpoint as a plain Qwen3.5 HF model directory.

Images without a region are trained with ``has_mask=False``, which zeroes the
mask embedding (plugin/modeling_gar_qwen35.py::_zero_skip_mask_embeds), so the
no-region path of a GAR checkpoint is exactly a plain Qwen3.5 forward with the
fine-tuned weights. This lets general benchmarks run it through the stock
Qwen3.5 code (HF / vLLM) with the base model's config, tokenizer and processor:

  * ``model.model.*`` -> ``model.*``; ``mask_patch_embedding.*`` is dropped.
  * embed_tokens was resized to the GAR tokenizer length; rows past it are
    filled from the base model so the vocab matches the base config.
  * base ``mtp.*`` weights are not trained by GAR and are not exported.

  python convert_gar_to_qwen35.py --checkpoint <swift ckpt> --base <Qwen3.5 dir> --output <dir>
"""
import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

EMBED_KEY = "model.language_model.embed_tokens.weight"
BASE_FILES = (
    "config.json",
    "chat_template.jinja",
    "merges.txt",
    "vocab.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "generation_config.json",
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--shard-gb", type=float, default=4.0)
    return p.parse_args()


def load_base_tensor(base: Path, key: str) -> torch.Tensor:
    weight_map = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
    with safe_open(str(base / weight_map[key]), "pt") as f:
        return f.get_tensor(key)


def save_sharded(state, output: Path, shard_bytes: int) -> None:
    shards, cur, cur_size = [], {}, 0
    for key in sorted(state):
        n = state[key].numel() * state[key].element_size()
        if cur and cur_size + n > shard_bytes:
            shards.append(cur)
            cur, cur_size = {}, 0
        cur[key] = state[key]
        cur_size += n
    shards.append(cur)

    weight_map, total = {}, 0
    for i, shard in enumerate(shards, start=1):
        name = f"model-{i:05d}-of-{len(shards):05d}.safetensors"
        save_file(shard, str(output / name), metadata={"format": "pt"})
        for key, t in shard.items():
            weight_map[key] = name
            total += t.numel() * t.element_size()
    index = {"metadata": {"total_size": total}, "weight_map": weight_map}
    (output / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    state = {}
    with safe_open(str(args.checkpoint / "model.safetensors"), "pt") as f:
        for key in f.keys():
            if key.startswith("mask_patch_embedding."):
                continue
            if not key.startswith("model.model."):
                raise SystemExit(f"unexpected key {key}")
            state[key.replace("model.model.", "model.", 1)] = f.get_tensor(key)

    cfg = json.loads((args.base / "config.json").read_text())
    vocab = cfg.get("text_config", cfg)["vocab_size"]
    embed = state[EMBED_KEY]
    if embed.shape[0] < vocab:
        base_embed = load_base_tensor(args.base, EMBED_KEY)
        state[EMBED_KEY] = torch.cat([embed, base_embed[embed.shape[0]:vocab].to(embed.dtype)], dim=0)
    elif embed.shape[0] > vocab:
        raise SystemExit(f"embed rows {embed.shape[0]} > base vocab {vocab}")

    save_sharded(state, args.output, int(args.shard_gb * 1024 ** 3))
    for name in BASE_FILES:
        if (args.base / name).exists():
            shutil.copy2(args.base / name, args.output / name)
    (args.output / "gar_export.json").write_text(json.dumps({
        "source_checkpoint": str(args.checkpoint),
        "base": str(args.base),
        "embed_rows_from_checkpoint": int(embed.shape[0]),
        "vocab_size": int(vocab),
    }, indent=2))
    print(f"exported {len(state)} tensors to {args.output}")


if __name__ == "__main__":
    main()
