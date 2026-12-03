#!/usr/bin/env python3
"""Run one resident vllm serve process. Model IDs and devices live in vllm_services.json."""
import argparse
import os
from pathlib import Path
import sys
from urllib.parse import urlsplit

from hf_backend import DEFAULT_MODELS, WORKSPACE
from vllm_client import DEFAULT_SERVICES, load_services


def command(args):
    service = load_services(args.config)[args.model]
    checkpoint = service['checkpoint']
    candidate = Path(checkpoint).expanduser()
    if candidate.is_dir():
        checkpoint = str(candidate.resolve())
    elif (WORKSPACE / candidate).is_dir():
        checkpoint = str((WORKSPACE / candidate).resolve())
    elif candidate.is_absolute() or checkpoint.startswith("."):
        raise ValueError(f'Missing model directory: {checkpoint}')
    # Otherwise preserve the Hugging Face repository ID for vLLM to resolve.
    endpoint = urlsplit(service['base_url'])
    if endpoint.hostname not in ('127.0.0.1', 'localhost') or endpoint.scheme != 'http':
        raise ValueError('Local launch requires an http://127.0.0.1:PORT/v1 endpoint.')
    kind = DEFAULT_MODELS[args.model][1]
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=args.gpu or service['gpu'], VLLM_USE_DEEP_GEMM='0',
               VLLM_DISABLED_KERNELS='deep_gemm', TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='4')
    executable = str(Path(sys.executable).with_name('vllm'))
    cmd = [executable, 'serve', str(checkpoint), '--host', '127.0.0.1', '--port', str(endpoint.port),
           '--served-model-name', service['served_model_name'], '--trust-remote-code', '--dtype', 'bfloat16',
           '--tensor-parallel-size', '1', '--api-server-count', '1', '--max-model-len', '12288',
           '--max-num-seqs', '2', '--max-num-batched-tokens', '4096',
           '--gpu-memory-utilization', str(args.gpu_memory_utilization),
           '--limit-mm-per-prompt', '{"image":1}' if kind == 'gar' else '{"image":2}',
           '--mm-processor-kwargs', '{"max_pixels":4456448}',
           '--default-chat-template-kwargs', '{"enable_thinking":false}',
           '--generation-config', 'vllm', '--enforce-eager']
    return cmd, env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=DEFAULT_MODELS)
    parser.add_argument('--config', type=Path, default=DEFAULT_SERVICES)
    parser.add_argument('--gpu')
    parser.add_argument('--gpu-memory-utilization', type=float, default=0.9)
    parser.add_argument('--dry-run', action='store_true')
    args, extra = parser.parse_known_args()
    if not 0 < args.gpu_memory_utilization <= 1:
        parser.error('--gpu-memory-utilization must be in (0,1]')
    cmd, env = command(args)
    cmd.extend(extra)
    if args.dry_run:
        import shlex
        print('CUDA_VISIBLE_DEVICES=' + env['CUDA_VISIBLE_DEVICES'], shlex.join(cmd))
    else:
        os.execvpe(cmd[0], cmd, env)


if __name__ == '__main__':
    main()
