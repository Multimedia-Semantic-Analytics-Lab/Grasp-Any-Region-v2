#!/usr/bin/env python3
"""Export GAR RGB/LLM weights without changing trained vocabulary rows.

The mask projection is retained as a separate sidecar for the serving adapter.
The plain exported architecture alone implements the explicit skip-mask path.
"""
import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from convert_gar_to_qwen35 import BASE_FILES, EMBED_KEY, save_sharded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / 'gar_export.json').exists():
        raise SystemExit('Export already exists; inspect rather than overwrite.')
    state, mask = {}, {}
    with safe_open(str(args.checkpoint / 'model.safetensors'), framework='pt') as f:
        for key in f.keys():
            if key.startswith('mask_patch_embedding.'):
                mask[key] = f.get_tensor(key)
            elif key.startswith('model.model.'):
                state[key.replace('model.model.', 'model.', 1)] = f.get_tensor(key)
            else:
                raise ValueError(f'Unexpected tensor: {key}')
    assert set(mask) == {'mask_patch_embedding.proj.weight', 'mask_patch_embedding.proj.bias'}
    vocab = state[EMBED_KEY].shape[0]
    cfg = json.loads((args.base / 'config.json').read_text())
    cfg['text_config']['vocab_size'] = vocab
    assert cfg.get('tie_word_embeddings', cfg['text_config'].get('tie_word_embeddings'))
    for name in BASE_FILES:
        source = args.base / name
        if source.exists():
            shutil.copy2(source, args.output / name)
    for name in ('tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja'):
        shutil.copy2(args.checkpoint / name, args.output / name)
    (args.output / 'config.json').write_text(json.dumps(cfg, indent=2) + '\n')
    save_sharded(state, args.output, 4 * 1024 ** 3)
    sidecar = args.output.parent / 'gar_mask_projection.safetensors'
    save_file(mask, str(sidecar), metadata={'format': 'pt'})
    report = {
        'checkpoint': str(args.checkpoint.resolve()), 'base_config': str(args.base.resolve()),
        'model_tensors': len(state), 'mask_tensors': len(mask), 'vocab_size': vocab,
        'vocabulary_padding_added': False, 'tokenizer': 'checkpoint',
        'plain_architecture_mask_mode': 'skip', 'mask_sidecar': str(sidecar.resolve()),
        'mask_mode_for_evaluation': 'pending',
    }
    (args.output / 'gar_export.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
