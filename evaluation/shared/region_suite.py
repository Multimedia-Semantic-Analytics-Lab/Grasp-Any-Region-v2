"""Parameter-driven inference for the paper's nine regional tasks.

The coordinator is stdlib-only. Each subprocess loads one model and runs its
assigned benchmarks serially; GPU parallelism is across benchmarks.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
BENCHES = ('dlc', 'paradlc', 'gar_vqa', 'gar_simple', 'gar_detailed', 'ferret', 'mdvp', 'paco', 'lvis')


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix='.' + path.name, suffix='.tmp')
    try:
        with os.fdopen(fd, 'w') as f:
            json.dump(value, f, ensure_ascii=False, indent=2)
            f.write('\n')
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def read_json(path):
    return json.loads(Path(path).read_text())


def expand_benches(values):
    selected = []
    for value in values:
        for name in value.split(','):
            group = BENCHES if name in ('all', 'region') else BENCHES[2:5] if name == 'gar' else (name,)
            for bench in group:
                if bench not in BENCHES:
                    raise ValueError(f'Unknown benchmark {bench!r}. Choose from {", ".join(BENCHES)}')
                if bench not in selected:
                    selected.append(bench)
    return selected


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--benches', nargs='+', required=True, help='all, region, gar, or benchmark names (space/comma separated)')
    p.add_argument('--model-kind', choices=['gar', 'lite'], required=True)
    p.add_argument('--model-path', required=True, help='Local checkpoint or Hugging Face model ID')
    p.add_argument('--base-model', help='Deprecated; export raw Swift checkpoints before evaluation')
    p.add_argument('--backend', choices=['hf', 'vllm'], default='hf')
    p.add_argument('--data-root', type=Path, default=Path('data/benchmarks'), help='Data root containing DLCBench, ParaDLC-Bench, GAR-Bench, Ferret-Bench and MDVP-Bench')
    p.add_argument('--test-data-root', type=Path, default=Path('test_data'), help='Root containing MDVP-PACO and MDVP-LVIS')
    p.add_argument('--coco-root', type=Path, default=Path('data/coco'), help='Root containing train2017/val2017')
    p.add_argument('--data-config', type=Path, help='JSON: {bench: {anno_file, image_folder, max_new_tokens?}}; relative paths resolve against this JSON')
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--gpus', default=None, help='Visible GPU IDs, comma separated. Defaults to CUDA_VISIBLE_DEVICES or 0. One model per GPU.')
    p.add_argument('--batch-size', type=int, default=1, help='vLLM batch size; HF processes samples sequentially')
    p.add_argument('--max-new-tokens', type=int, help='Override all per-benchmark generation limits')
    p.add_argument('--max-model-len', type=int, default=32768, help='vLLM context limit')
    p.add_argument('--max-pixels', type=int, default=4352*1024)
    p.add_argument('--min-pixels', type=int, default=4*1024, help='Lite image resize lower bound')
    p.add_argument('--gpu-memory-utilization', type=float, default=0.8, help='vLLM only')
    p.add_argument('--max-num-seqs', type=int, default=4, help='vLLM only')
    p.add_argument('--enforce-eager', action='store_true', help='vLLM: disable CUDA graphs/compilation')
    p.add_argument('--max-images-per-prompt', type=int, default=32, help='Lite bbox_crop image limit')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--region-mode', choices=['bbox', 'crop', 'bbox_crop'], default='bbox', help='Lite only')
    p.add_argument('--bbox-format', choices=['qwen', 'xyxy', 'norm_xyxy'], default='qwen')
    p.add_argument('--bbox-crop-prompt', choices=['legacy', 'original_crop'], default='original_crop')
    p.add_argument('--region-prompt', choices=['gar', 'question'], default='gar', help='Ferret/MDVP fixed caption instruction or source question')
    p.add_argument('--class-prompt', choices=['describe', 'osprey'], default='describe', help='PACO/LVIS detailed caption or short category answer')
    p.add_argument('--empty-think', choices=['auto', 'keep', 'strip'], default='auto', help='Lite chat prefix; auto follows checkpoint metadata')
    p.add_argument('--limit', type=int, help='Maximum samples PER benchmark; omit for full inference')
    p.add_argument('--save-every', type=int, default=20)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--resume', action='store_true', help='Reuse valid results only when model/protocol/data signatures match')
    mode.add_argument('--overwrite', action='store_true', help='Replace selected benchmark results')
    p.add_argument('--continue-on-error', action='store_true', help='Record failures and run remaining work; still exit nonzero')
    p.add_argument('--dry-run', action='store_true', help='Print resolved paths and GPU assignments without reading data/loading models')
    p.add_argument('--check-data', action='store_true', help='Validate selected images, masks and prompts without loading a model')
    return p


def resolve_jobs(args):
    root, test, coco = args.data_root, args.test_data_root, args.coco_root
    gar = root / 'GAR-Bench/annotations'
    defaults = {
        'dlc': (root/'DLCBench/annotations.json', root/'DLCBench', 256),
        'paradlc': (root/'ParaDLC-Bench/annotations/annotations.json', root/'ParaDLC-Bench/annotations/images', 256),
        'gar_vqa': (gar/'GAR-Bench-VQA.json', gar, 1024),
        'gar_simple': (gar/'GAR-Bench-Caption-Simple.json', gar, 1024),
        'gar_detailed': (gar/'GAR-Bench-Caption-Detailed.json', gar, 1024),
        'ferret': (root/'Ferret-Bench/annotations/box_refer_caption.json', root/'Ferret-Bench/annotations/coco/val2017', 1024),
        'mdvp': (root/'MDVP-Bench/annotations/mdvp_caption_mask.json', root/'MDVP-Bench', 1024),
        'paco': (test/'MDVP-PACO/paco_val_1k_category.json', coco, 128 if args.class_prompt == 'osprey' else 1024),
        'lvis': (test/'MDVP-LVIS/lvis_val_1k_category.json', coco, 128 if args.class_prompt == 'osprey' else 1024),
    }
    overrides = read_json(args.data_config) if args.data_config else {}
    if not isinstance(overrides, dict) or set(overrides)-set(BENCHES):
        raise ValueError('data-config must be an object keyed by supported benchmark names')
    jobs = []
    for bench in expand_benches(args.benches):
        anno, images, tokens = defaults[bench]
        extra = overrides.get(bench, {})
        if not isinstance(extra, dict) or set(extra)-{'anno_file', 'image_folder', 'max_new_tokens'}:
            raise ValueError(f'Invalid data-config entry: {bench}')
        paths = []
        for key, default in [('anno_file', anno), ('image_folder', images)]:
            path = Path(extra.get(key, default)).expanduser()
            if key in extra and not path.is_absolute():
                path = args.data_config.resolve().parent / path
            paths.append(str(path.resolve()))
        tokens = args.max_new_tokens if args.max_new_tokens is not None else extra.get('max_new_tokens', tokens)
        if not isinstance(tokens, int) or tokens < 1:
            raise ValueError(f'{bench}: max_new_tokens must be positive')
        jobs.append(dict(bench=bench, anno_file=paths[0], image_folder=paths[1], max_new_tokens=tokens,
                         output=str(args.output_dir.resolve()/f'{bench}.json')))
    return jobs


def fingerprint(args, job):
    # Record local weights by size/mtime (not an expensive full checkpoint hash).
    # Remote IDs are resolved to an immutable snapshot before entering this function.
    model = Path(args.model_path)
    model_files = sorted(set(model.glob('*.json')) | set(model.glob('*.safetensors')))
    protocol_keys = ('model_kind', 'model_path', 'base_model', 'backend', 'max_pixels', 'min_pixels',
                     'region_mode', 'bbox_format', 'bbox_crop_prompt', 'region_prompt', 'class_prompt',
                     'empty_think', 'seed', 'max_model_len')
    source_files = [Path(__file__), Path(__file__).with_name('region_suite_worker.py'),
                    Path(__file__).with_name('gar_infer_bench.py'), Path(__file__).with_name('qwen_base_region_bench.py'),
                    ROOT/'inference/hf_inference.py']
    data = {'protocol_version': 1, 'options': {k: getattr(args, k) for k in protocol_keys},
            'model_files': [(str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in model_files],
            'model_code_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in sorted(model.glob('*.py'))},
            'annotation_sha256': hashlib.sha256(Path(job['anno_file']).read_bytes()).hexdigest(),
            'dataset': {k: job[k] for k in ('bench', 'anno_file', 'image_folder', 'max_new_tokens')},
            'source_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files}}
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest(), data


def main():
    p = parser()
    args = p.parse_args()
    try:
        for key in ('batch_size', 'max_pixels', 'min_pixels', 'max_num_seqs', 'max_model_len', 'max_images_per_prompt', 'save_every'):
            if getattr(args, key) < 1:
                raise ValueError(f'--{key.replace("_", "-")} must be positive')
        if args.limit is not None and args.limit < 1:
            raise ValueError('--limit must be positive')
        if args.max_pixels < args.min_pixels or args.max_pixels % 1024:
            raise ValueError('--max-pixels must be >= min-pixels and a multiple of 1024')
        if not 0 < args.gpu_memory_utilization <= 1:
            raise ValueError('--gpu-memory-utilization must be in (0, 1]')
        if args.base_model:
            raise ValueError('--base-model is no longer needed. Export with train/sft/gar_v2/export_hf.py '
                             'and pass that directory as --model-path.')
        gpus = (args.gpus if args.gpus is not None else os.environ.get('CUDA_VISIBLE_DEVICES', '0')).split(',')
        gpus = [g.strip() for g in gpus if g.strip()]
        if not gpus or len(gpus) != len(set(gpus)) or '-1' in gpus:
            raise ValueError('--gpus must contain distinct visible GPU IDs')
        jobs = resolve_jobs(args)
        for i, job in enumerate(jobs):
            job['gpu'] = gpus[i % len(gpus)]
        if args.dry_run:
            print(json.dumps(jobs, indent=2))
            return 0
        missing = [f'{j["bench"]}: {j[k]}' for j in jobs for k in ('anno_file', 'image_folder')
                   if not (Path(j[k]).is_file() if k == 'anno_file' else Path(j[k]).is_dir())]
        if missing:
            raise ValueError('Missing datasets:\n' + '\n'.join(missing))
        if args.check_data:
            from region_suite_worker import check_data
            return check_data(args, jobs)
        model_path = Path(args.model_path).expanduser()
        if not model_path.is_dir():
            if model_path.is_absolute() or args.model_path.startswith(('.', '~')):
                raise ValueError(f'Model directory does not exist: {model_path}')
            from huggingface_hub import snapshot_download
            model_path = Path(snapshot_download(args.model_path))
        args.model_path = str(model_path.resolve())
        if args.model_kind == 'gar' and args.backend == 'hf':
            config = read_json(model_path / 'config.json')
            if not config.get('gar_runtime'):
                raise ValueError('Expected a self-contained GAR export. Run train/sft/gar_v2/export_hf.py first.')
        args.model_path = str(Path(args.model_path).resolve())
        args.output_dir.mkdir(parents=True, exist_ok=True)
        with (args.output_dir/'.suite.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError('Another suite is writing this output directory')
            for job in jobs:
                signature, details = fingerprint(args, job)
                job['signature'] = signature
                job['signature_details'] = details
                output, meta = Path(job['output']), Path(job['output']).with_suffix('.state.json')
                if output.exists() or meta.exists():
                    if not args.resume and not args.overwrite:
                        raise ValueError(f'{output} already exists. Use --resume, --overwrite, or a new --output-dir')
                    if args.resume and (not meta.exists() or read_json(meta).get('signature') != signature):
                        raise ValueError(f'{job["bench"]}: resume signature mismatch (model, protocol, data or source changed)')
            return launch(args, jobs, gpus)
    except (ValueError, OSError) as exc:
        p.exit(2, f'Error: {exc}\n')


def launch(args, jobs, gpus):
    processes, logs = [], []
    options = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    run_dir = Path(tempfile.mkdtemp(prefix='region-suite-', dir=args.output_dir))
    try:
        for i, gpu in enumerate(gpus):
            assigned = [j for j in jobs if j['gpu'] == gpu]
            if not assigned:
                continue
            config = run_dir / f'worker-{i}.json'
            atomic_json(config, {'args': options, 'jobs': assigned})
            log_path = run_dir / f'worker-{i}.log'
            handle = log_path.open('w')
            logs.append(handle)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, PYTHONUNBUFFERED='1')
            process = subprocess.Popen([sys.executable, str(Path(__file__).with_name('region_suite_worker.py')), str(config)],
                                       env=env, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
            processes.append(process)
            print(f'GPU {gpu}: {", ".join(j["bench"] for j in assigned)}; log: {log_path}', flush=True)
        codes = [process.wait() for process in processes]
    except BaseException:
        for process in processes:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
        for process in processes:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        raise
    finally:
        for handle in logs:
            handle.close()
    states = {}
    for job in jobs:
        meta = Path(job['output']).with_suffix('.state.json')
        states[job['bench']] = read_json(meta) if meta.exists() else {'status': 'not_started'}
    summary = {'worker_exit_codes': codes, 'log_dir': str(run_dir.resolve()), 'benchmarks': states}
    atomic_json(args.output_dir/'summary.json', summary)
    for bench, state in states.items():
        print(f'{bench}: {state.get("status")} ({state.get("successful", 0)}/{state.get("selected", "?")})')
    return int(any(codes) or any(s.get('status') != 'complete' for s in states.values()))


if __name__ == '__main__':
    sys.exit(main())
