"""Run the 11 general benchmarks against an already running GAR/Lite vLLM service.

Serve the exported package with inference/vllm/serve_models.sh first. This client
never converts model weights, starts GPU services, or imports training code.
Judging is controlled by upstream VLMEvalKit and is opt-in via --mode all.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from urllib.parse import urlsplit

from run_hf_general_region import DATASETS


def configuration(model_name, api_base, datasets):
    endpoint = urlsplit(api_base)
    if endpoint.scheme not in ('http', 'https') or not endpoint.netloc:
        raise ValueError('--api-base must be an HTTP(S) URL')
    api_base = api_base.rstrip('/')
    if not api_base.endswith('/chat/completions'):
        api_base += '/chat/completions'
    return {
        'model': {model_name: {
            'class': 'LMDeployAPI', 'model': model_name, 'api_base': api_base, 'key': 'EMPTY',
            'temperature': 0.0, 'top_p': 1.0, 'max_tokens': 4096, 'retry': 3, 'timeout': 900,
            'local_media': False, 'chat_template_kwargs': {'enable_thinking': False},
        }},
        'data': {name: {'class': DATASETS[name], 'dataset': name} for name in datasets},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--vlmevalkit-root', type=Path, required=True, help='Upstream VLMEvalKit checkout')
    parser.add_argument('--model-name', required=True, help='Exact served-model-name in the vLLM service')
    parser.add_argument('--api-base', default='http://127.0.0.1:8000/v1')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--datasets', nargs='+', choices=list(DATASETS), default=list(DATASETS))
    parser.add_argument('--mode', choices=['infer', 'all'], default='infer')
    parser.add_argument('--judge', help='Upstream judge model; configure credentials/endpoints separately')
    parser.add_argument('--api-nproc', type=int, default=4)
    parser.add_argument('--dry-run', action='store_true', help='Print the plan without writes or API requests')
    args = parser.parse_args(argv)
    if args.api_nproc < 1:
        parser.error('--api-nproc must be positive')
    if args.judge and args.mode != 'all':
        parser.error('--judge requires --mode all')
    root, output = args.vlmevalkit_root.resolve(), args.output.resolve()
    if not (root / 'run.py').is_file():
        parser.error(f'Upstream VLMEvalKit run.py not found in {root}')
    config = configuration(args.model_name, args.api_base, args.datasets)
    config_path = output / 'vlmeval_config.json'
    command = [sys.executable, str(root / 'run.py'), '--config', str(config_path),
               '--work-dir', str(output), '--mode', args.mode, '--api-nproc', str(args.api_nproc)]
    if args.judge:
        command += ['--judge', args.judge]
    if args.dry_run:
        print(json.dumps({'config': config, 'command': command}, indent=2))
        return 0
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError('Output belongs to a different model/protocol; use a new output directory')
    output.mkdir(parents=True, exist_ok=True)
    if not config_path.exists():
        with config_path.open('x') as stream:
            json.dump(config, stream, indent=2)
    return subprocess.run(command, cwd=root).returncode


if __name__ == '__main__':
    sys.exit(main())
