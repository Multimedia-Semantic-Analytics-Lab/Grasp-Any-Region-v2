"""Overlap region work, pooled sample-level inference and native judging."""
import copy
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import shutil
import signal
import socket
import subprocess
import time
import urllib.request

EVAL = Path(__file__).resolve().parents[3]
WORKSPACE = EVAL.parent.parent
PRIORITY = ['AI2D_TEST', 'MMBench_DEV_EN_V11', 'MathVista_MINI', 'MMMU_DEV_VAL',
            'MMStar', 'DocVQA_VAL', 'ChartQA_TEST', 'HallusionBench', 'RealWorldQA', 'POPE', 'OCRBench']


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def quarantine_broken_infer_caches(root):
    """Keep interrupted pickle writes as evidence, outside native reuse names."""
    import pickle
    quarantined = []
    for path in root.glob('*/infer/*/T*/*_checkpoint.pkl'):
        try:
            with path.open('rb') as handle:
                pickle.load(handle)
        except (EOFError, pickle.UnpicklingError):
            target = path.with_name(path.name + '.corrupt-' + secrets.token_hex(4))
            path.rename(target)
            quarantined.append(str(target))
    return quarantined


def verify_judge_input(original, judged, expected_digest):
    import pandas as pd
    if digest(original) != expected_digest:
        raise ValueError('Original inference artifact changed')
    if digest(judged) == expected_digest:
        return
    # Native MMBench rewrites XLSX after converting index to int. Compare cells,
    # not ZIP metadata, while still protecting the immutable inference artifact.
    a = pd.read_excel(original, keep_default_na=False)
    b = pd.read_excel(judged, keep_default_na=False)
    try:
        pd.testing.assert_frame_equal(a, b, check_dtype=False, check_exact=True)
    except AssertionError as exc:
        raise ValueError('Judge input table changed') from exc


def gpu_layout(args):
    initial = (args.infer_gpu or args.infer_gpus).split(',')
    judges = args.general_judge_gpus.split(',')
    ids = initial + [args.region_gpu, args.dlc_judge_gpu] + judges
    if any(not x.isdigit() for x in ids) or len(ids) != len(set(ids)) or len(judges) != 4:
        raise ValueError('Use disjoint numeric GPU IDs and exactly four general judge GPUs')
    return initial, judges


def available_jobs(benches, stage, limit):
    active = sum(v['state'] == stage for v in benches.values())
    source = 'pending' if stage == 'infer' else 'inferred'
    return [k for k in PRIORITY if k in benches and benches[k]['state'] == source][:max(0, limit - active)]


def external_region_released(args):
    path = getattr(args, 'defer_region_gpu_until', None)
    if path is None:
        return True
    try:
        return json.loads(path.read_text()).get('gpu_released') is True
    except (OSError, ValueError):
        return False


def native_info(root, bench, scored=False):
    import pandas as pd
    status_file = root / 'status.json'
    if not status_file.exists():
        candidates = sorted(root.glob('T*/status.json'), key=lambda p: p.stat().st_mtime)
        if not candidates:
            raise ValueError(f'No native status for {bench}')
        status_file = candidates[-1]
    run = status_file.resolve().parent
    status = json.loads(status_file.read_text())
    item = status['datasets'][bench]
    if item.get('status') != 'done' or item.get('error_message') or item.get('skip_reason') not in (None, 'mode_infer'):
        raise ValueError(f'Native stage incomplete: {bench}: {item}')
    pred = run / item['prediction_file']
    data = pd.read_excel(pred, keep_default_na=False)
    texts = data.prediction.fillna('').astype(str)
    if data.empty or not data['index'].is_unique or texts.str.strip().eq('').any() or texts.str.contains(r'Failed to obtain answer|</?think>').any():
        raise ValueError(f'Invalid predictions: {bench}')
    if scored and (not item.get('metrics') or not all(math.isfinite(x) for x in item['metrics'].values())):
        raise ValueError(f'Missing/invalid metrics: {bench}')
    return run, item, pred


def validate_region(out):
    annotations = {'gar_vqa': 'GAR-Bench-VQA.json', 'gar_simple': 'GAR-Bench-Caption-Simple.json',
                   'gar_detailed': 'GAR-Bench-Caption-Detailed.json'}
    for bench in ('dlc', *annotations):
        data = json.loads((out / 'region' / f'{bench}.json').read_text())
        texts = list(data.values()) if isinstance(data, dict) else [x['model_output'] for x in data]
        expected = (len(json.loads((EVAL / 'benchmark/DLCBench/annotations.json').read_text())['annotations'])
                    if bench == 'dlc' else len(json.loads((EVAL / 'benchmark/GAR-Bench/annotations' / annotations[bench]).read_text())))
        if len(texts) != expected or any(not t.strip() or '<think>' in t or '</think>' in t or t.startswith('Error:') or 'Failed to obtain answer' in t for t in texts):
            raise ValueError(f'Invalid region predictions: {bench}')
    return json.loads((out / 'region/gar_vqa_acc.json').read_text())


def validate_dlc(out):
    scores = json.loads((out / 'region/dlc_eval.json').read_text())
    keys = json.loads((EVAL / 'benchmark/DLCBench/qa.json').read_text())
    metrics = {k: scores[k] for k in ('avg_pos', 'avg_neg', 'recognition_accuracy')}
    if not set(keys).issubset(scores) or not all(math.isfinite(v) for v in metrics.values()):
        raise ValueError('DLC scores incomplete')
    return metrics


def gar_protocol(args, model):
    checkpoint = getattr(args, 'gar_checkpoint', None)
    if checkpoint is None:
        return None
    requested_checkpoint = str(checkpoint.absolute())
    checkpoint = checkpoint.resolve()
    report = json.loads((model / 'gar_export.json').read_text())
    if Path(report['checkpoint']).resolve() != checkpoint:
        raise ValueError('GAR export does not match the requested checkpoint')
    train = json.loads((checkpoint / 'args.json').read_text())
    if train.get('model_type') != 'qwen35_gar':
        raise ValueError('Expected a native ms-swift qwen35_gar checkpoint')
    sidecar = model.parent / 'gar_mask_projection.safetensors'
    if Path(report['mask_sidecar']).resolve() != sidecar.resolve():
        raise ValueError('GAR mask sidecar path mismatch')
    for filename in ('tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja'):
        if digest(model / filename) != digest(checkpoint / filename):
            raise ValueError(f'GAR export changed checkpoint {filename}')
    weights = checkpoint / 'model.safetensors'
    return {'checkpoint': str(checkpoint), 'requested_checkpoint': requested_checkpoint,
            'general_mask': 'all1', 'region_mode': 'native_gar',
            'checkpoint_weights_sha256': digest(weights),
            'args_sha256': digest(checkpoint / 'args.json'),
            'mask_projection_sha256': digest(sidecar),
            'adapter_sha256': digest(EVAL / 'scripts/general/gar_all1.py'),
            'export_report_sha256': digest(model / 'gar_export.json')}


def run(args, datasets):
    initial, judges = gpu_layout(args)
    all_ports = [args.pool_port, 8001, 8020, *range(args.replica_port, args.replica_port + len(initial) + 2)]
    if len(all_ports) != len(set(all_ports)) or any(not 0 < p < 65536 for p in all_ports):
        raise ValueError('Service ports overlap or are outside 1-65535')
    model, out = args.model_path.resolve(), args.output.resolve()
    cfg = {'model': {model.name: dict(
        temperature=0.0, top_p=1.0, top_k=-1, presence_penalty=0.0, repetition_penalty=1.0,
        max_tokens=4096, retry=6, timeout=900, local_media=True,
        chat_template_kwargs={'enable_thinking': False}, **{'class': 'LMDeployAPI'},
        model=model.name, api_base=f'http://127.0.0.1:{args.pool_port}/v1/chat/completions', key='EMPTY')},
        'data': {k: {'class': datasets[k], 'dataset': k} for k in args.datasets}}
    effective_initial = initial + [args.region_gpu, args.dlc_judge_gpu] if args.skip_region else initial
    if getattr(args, 'defer_region_gpu_until', None):
        effective_initial = [gpu for gpu in effective_initial if gpu != args.region_gpu]
    plan = {'initial_inference_gpus': effective_initial, 'region_gpu': args.region_gpu,
            'dlc_judge_gpu': args.dlc_judge_gpu, 'general_judge_gpus': judges,
            'replica_capacity': args.replica_concurrency, 'infer_workers': args.infer_workers,
            'judge_workers': args.judge_workers, 'request_concurrency': args.api_nproc,
            'skip_region': args.skip_region, 'sample_level_pool': True,
            'release_region_gpus_to_pool': True, 'config': cfg}
    if getattr(args, 'gar_checkpoint', None):
        plan['gar'] = gar_protocol(args, model)
    if getattr(args, 'defer_region_gpu_until', None):
        plan['defer_region_gpu_until'] = str(args.defer_region_gpu_until.absolute())
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0
    if not (model / 'config.json').is_file():
        raise ValueError(f'Missing checkpoint: {model}')
    if (WORKSPACE / 'VLMEvalKit/.env').exists():
        raise ValueError('Inspect VLMEvalKit/.env before running; it may override judge routing')
    out.mkdir(parents=True, exist_ok=True)
    # Keep the descriptor alive for the entire run, including process cleanup.
    with (out / 'suite.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run_locked(args, model, out, cfg, plan)


def run_locked(args, model, out, cfg, plan):
    protocol = {'model': str(model), 'model_config_sha256': digest(model / 'config.json'),
                'tokenizer_config_sha256': digest(model / 'tokenizer_config.json'),
                'weight_files': {p.name: [p.stat().st_size, p.stat().st_mtime_ns]
                                 for p in sorted(model.glob('*.safetensors'))},
                'config': cfg, 'skip_region': args.skip_region, 'keep_empty_think': True,
                'general_judge': 'Qwen2.5-72B-Instruct', 'dlc_judge': 'Llama-3.1-8B-Instruct'}
    if 'gar' in plan:
        protocol['gar'] = plan['gar']
    if 'defer_region_gpu_until' in plan:
        protocol['defer_region_gpu_until'] = plan['defer_region_gpu_until']
    state_file = out / 'suite.json'
    if state_file.exists():
        if not args.resume:
            raise ValueError('Output exists; use --resume explicitly')
        state = json.loads(state_file.read_text())
        if state.get('scheduler') != 'dynamic-v1' or state.get('protocol') != protocol:
            raise ValueError('Resume requires the same dynamic scheduler, checkpoint and evaluation protocol')
        for job in state.get('jobs', {}).values():
            proc = Path('/proc') / str(job['pid'])
            if proc.exists() and (proc / 'stat').read_text().split()[2] != 'Z':
                raise ValueError(f"Previous child still alive: {job['pid']}")
    else:
        if any(p.name != 'suite.lock' for p in out.iterdir()):
            raise ValueError('Fresh runs require an empty output directory')
        state = {'created_at': now(), 'scheduler': 'dynamic-v1', 'protocol': protocol,
                 'model': str(model), 'keep_empty_think': True, 'datasets': args.datasets,
                 'benchmarks': {k: {'state': 'pending'} for k in args.datasets},
                 'general_results': {}, 'region_state': 'skipped' if args.skip_region else 'pending',
                 'scope': 'Native general default; DLC Llama; GAR-VQA accuracy; GAR captions inference only'}
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')
    logs = out / 'logs' / (stamp + '-' + secrets.token_hex(3))
    logs.mkdir(parents=True)
    state.update(state='starting', pid=os.getpid(), jobs={}, errors=[], plan=plan, logs=str(logs))
    state.pop('error', None)
    initial = plan['initial_inference_gpus']
    pool_gpus = list(dict.fromkeys(initial + [args.region_gpu, args.dlc_judge_gpu]))
    ports = {gpu: args.replica_port + i for i, gpu in enumerate(pool_gpus)}
    all_ports = [args.pool_port, 8001, 8020, *ports.values()]
    env = dict(os.environ, PYTHONUNBUFFERED='1', HF_HUB_OFFLINE='1',
               NO_PROXY='127.0.0.1,localhost,::1', no_proxy='127.0.0.1,localhost,::1',
               OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', TOKENIZERS_PARALLELISM='false',
               VLLM_WORKER_MULTIPROC_METHOD='spawn', VLLM_USE_DEEP_GEMM='0', VLLM_DISABLED_KERNELS='deep_gemm',
               LMUData=str(EVAL / 'data/general_vlmeval'), LOCAL_LLM='qwen25_72b_judge',
               OPENAI_API_BASE='http://127.0.0.1:8020/v1/chat/completions', OPENAI_API_KEY='EMPTY',
               LMDEPLOY_API_KEY='EMPTY', PRED_FORMAT='xlsx', EVAL_FORMAT='csv')
    if 'gar' in plan:
        env['PYTHONPATH'] = str(EVAL / 'scripts/general') + os.pathsep + env.get('PYTHONPATH', '')
    for key in ('WORLD_SIZE', 'RANK', 'LOCAL_RANK', 'LOCAL_WORLD_SIZE', 'BOYUE', 'BOYUE_API_BASE',
                'BOYUE_API_KEY', 'MMEVAL_ROOT', 'EVAL_PROXY', 'SPLIT_THINK'):
        env.pop(key, None)
    children, services, ready = {}, {}, set()
    token = secrets.token_hex(24)
    benches = state['benchmarks']
    canonical = out / 'general' / model.name
    merged = canonical / ('T' + stamp)
    merged.mkdir(parents=True, exist_ok=True)
    aggregate = {'model_name': model.name, 'eval_id': merged.name, 'datasets': state['general_results']}

    def persist():
        state['updated_at'] = now()
        save(state_file, state)
        save(merged / 'status.json', aggregate)
        tmp = canonical / 'status.link.tmp'
        tmp.unlink(missing_ok=True)
        tmp.symlink_to(merged / 'status.json')
        tmp.replace(canonical / 'status.json')

    def start(name, command, extra=None, service=None):
        with (logs / f'{name}.log').open('w') as log:
            p = subprocess.Popen(command, cwd=WORKSPACE, env={**env, **(extra or {})},
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True)
        children[name] = p
        state['jobs'][name] = {'pid': p.pid, 'command': command, 'state': 'running', 'started_at': now()}
        if service:
            services[name] = (*service, time.monotonic() + 900)
        persist()

    def stop(name):
        if name not in children:
            return
        p = children[name]
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGTERM)
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
        if state['jobs'][name]['state'] == 'running':
            state['jobs'][name].update(state='stopped', exit_code=p.returncode, finished_at=now())
        services.pop(name, None)
        ready.discard(name)

    serve = [args.vllm_python, '-m', 'vllm.entrypoints.openai.api_server']

    def replica(gpu):
        name = f'model{gpu}'
        if gpu == args.region_gpu and not external_region_released(args):
            return
        if name in children or not any(v['state'] in ('pending', 'infer') for v in benches.values()):
            return
        overrides = (['--model-class-overrides',
                      '{"Qwen3_5ForConditionalGeneration":"gar_all1:Qwen35GARAll1"}']
                     if 'gar' in plan else [])
        start(name, serve + ['--model', str(model), '--served-model-name', model.name,
              '--host', '127.0.0.1', '--port', str(ports[gpu]), '--dtype', 'bfloat16',
              '--default-chat-template-kwargs', '{"enable_thinking": false}',
              '--allowed-local-media-path', str(WORKSPACE), '--max-model-len', '32768',
              '--max-num-seqs', str(max(32, args.replica_concurrency)), '--max-num-batched-tokens', '8192',
              '--gpu-memory-utilization', '0.45', '--enforce-eager'] + overrides,
              {'CUDA_VISIBLE_DEVICES': gpu}, (ports[gpu], model.name))

    def native_root(bench, stage):
        return out / 'general_workers' / bench / stage / model.name

    def collect(bench):
        run_dir, item, pred = native_info(native_root(bench, 'judge'), bench, True)
        _, _, original = native_info(native_root(bench, 'infer'), bench)
        verify_judge_input(original, pred, benches[bench]['prediction_sha256'])
        for source in run_dir.iterdir():
            if source.is_file() and source.name.startswith(model.name + '_'):
                shutil.copy2(source, merged / source.name)
                dest = canonical / source.name
                dest.unlink(missing_ok=True)
                dest.symlink_to(merged / source.name)
        aggregate['datasets'][bench] = item
        benches[bench]['state'] = 'done'

    def stage(bench, phase):
        root = native_root(bench, phase)
        root.mkdir(parents=True, exist_ok=True)
        if phase == 'judge':
            source, _, _ = native_info(native_root(bench, 'infer'), bench)
            seed = root / source.name
            if not seed.exists():
                seed.symlink_to(source, target_is_directory=True)
        config = out / 'general_workers' / bench / 'config.json'
        subset = copy.deepcopy(cfg)
        subset['data'] = {bench: cfg['data'][bench]}
        save(config, subset)
        benches[bench]['state'] = phase
        start(f'{phase}_{bench}', [args.eval_python, str(WORKSPACE / 'VLMEvalKit/run.py'),
              '--config', str(config), '--mode', 'infer' if phase == 'infer' else 'eval',
              '--work-dir', str(root.parent), '--reuse', '--reuse-aux', 'all',
              '--api-nproc', str(args.api_nproc), '--judge', 'qwen25_72b_judge',
              '--judge-base-url', 'http://127.0.0.1:8020/v1', '--judge-key', 'EMPTY',
              '--judge-api-nproc', str(args.judge_nproc)])

    def interrupt(signum, frame):
        raise KeyboardInterrupt(f'signal {signum}')

    signal.signal(signal.SIGTERM, interrupt)
    try:
        # Resume from validated durable artifacts, never just an old exit code.
        if args.resume:
            state.setdefault('quarantined_caches', []).extend(
                quarantine_broken_infer_caches(out / 'general_workers'))
        for bench in benches:
            if benches[bench]['state'] == 'done':
                collect(bench)
            else:
                try:
                    _, _, pred = native_info(native_root(bench, 'infer'), bench)
                    benches[bench].update(state='inferred', prediction_sha256=digest(pred))
                except (ValueError, KeyError, OSError):
                    benches[bench]['state'] = 'pending'
        if state['region_state'] == 'done':
            state['gar_vqa_results'] = validate_region(out)
            state['dlc_results'] = validate_dlc(out)
        elif state['region_state'] != 'skipped':
            try:
                state['gar_vqa_results'] = validate_region(out)
                state['region_state'] = 'inferred'
            except (ValueError, KeyError, OSError):
                state['region_state'] = 'pending'
        if all(v['state'] == 'done' for v in benches.values()) and state['region_state'] in ('done', 'skipped'):
            state['state'] = 'complete'
            return 0
        for port in all_ports:
            with socket.socket() as sock:
                sock.bind(('127.0.0.1', port))
        subprocess.run([args.vllm_python, '-c',
            "from transformers import AutoTokenizer; import sys; "
            "t=AutoTokenizer.from_pretrained(sys.argv[1],local_files_only=True); "
            "p=t.apply_chat_template([{'role':'user','content':'Test'}],tokenize=False,add_generation_prompt=True,enable_thinking=False); "
            "assert p.endswith('<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n'),repr(p)",
            str(model)], env=env, check=True)
        save(out / 'general_config.json', cfg)
        start('pool', [args.eval_python, str(EVAL / 'scripts/general/inference_pool.py'),
              '--model', model.name, '--port', str(args.pool_port), '--capacity', str(args.replica_concurrency)],
              {'POOL_ADMIN_TOKEN': token}, (args.pool_port, model.name))
        for gpu in initial:
            replica(gpu)
        start('general_judge', ['bash', str(EVAL / 'scripts/general/serve_general_judge.sh')],
              {'CUDA_VISIBLE_DEVICES': ','.join(plan['general_judge_gpus']), 'JUDGE_PYTHON': args.vllm_python},
              (8020, 'qwen25_72b_judge'))
        if state['region_state'] == 'pending':
            if 'gar' in plan:
                region_command = [args.vllm_python, str(EVAL / 'run_eval.py'), 'gar', '--stage', 'infer', '--',
                    '--bench', 'dlc', 'gar', '--checkpoint', plan['gar']['checkpoint'],
                    '--model_name', model.name, '--output', str(out / 'region'),
                    '--num-gpus', '1', '--max_new_tokens', '4096', '--save-every', '20', '--resume']
            else:
                region_command = [args.vllm_python, str(EVAL / 'run_eval.py'), 'dlc', '--stage', 'infer', '--',
                  '--bench', 'dlc', 'gar', '--model-path', str(model), '--model-name', 'region', '--output', str(out),
                  '--region-mode', 'bbox', '--bbox-format', 'qwen', '--keep-empty-think', '--backend', 'vllm',
                  '--batch-size', '16', '--max-model-len', '8192', '--max-num-seqs', '64',
                  '--gpu-memory-utilization', '0.45', '--save-every', '20']
            start('region_infer', region_command, {'CUDA_VISIBLE_DEVICES': args.region_gpu})
            state['region_state'] = 'infer'
        else:
            replica(args.region_gpu)
        if state['region_state'] not in ('done', 'skipped'):
            start('dlc_judge', serve + ['--model', 'data/path_placeholder',
                  '--served-model-name', 'llama3.1-8b', '--host', '127.0.0.1', '--port', '8001',
                  '--dtype', 'bfloat16', '--max-model-len', '8192', '--max-num-seqs', '32',
                  '--gpu-memory-utilization', '0.45', '--enforce-eager'],
                  {'CUDA_VISIBLE_DEVICES': args.dlc_judge_gpu}, (8001, 'llama3.1-8b'))
        else:
            replica(args.dlc_judge_gpu)
        state['state'] = 'running'
        while True:
            if getattr(args, 'defer_region_gpu_until', None):
                replica(args.region_gpu)
            for name, (port, alias, deadline) in list(services.items()):
                if children[name].poll() is not None:
                    raise RuntimeError(f'Service exited: {name}; see {logs}')
                if name in ready:
                    continue
                try:
                    with urllib.request.urlopen(f'http://127.0.0.1:{port}/v1/models', timeout=0.5) as r:
                        listing = json.load(r)
                    if alias not in [x['id'] for x in listing['data']]:
                        raise ValueError(f'Wrong served model: {name}')
                    if name.startswith('model'):
                        request = urllib.request.Request(f'http://127.0.0.1:{args.pool_port}/backends',
                            data=json.dumps({'url': f'http://127.0.0.1:{port}'}).encode(),
                            headers={'Authorization': f'Bearer {token}', 'Content-Type': 'application/json'})
                        with urllib.request.urlopen(request, timeout=2) as response:
                            response.read()
                    ready.add(name)
                    state['jobs'][name]['ready_at'] = now()
                except OSError:
                    if time.monotonic() > deadline:
                        raise RuntimeError(f'Service readiness timeout: {name}')
            for name, p in list(children.items()):
                if name in services or state['jobs'][name]['state'] != 'running' or p.poll() is None:
                    continue
                state['jobs'][name].update(state='done' if p.returncode == 0 else 'failed',
                                           exit_code=p.returncode, finished_at=now())
                if p.returncode:
                    raise RuntimeError(f'{name} exited {p.returncode}')
                if name == 'region_infer':
                    state['gar_vqa_results'] = validate_region(out)
                    state['region_state'] = 'inferred'
                    replica(args.region_gpu)
                elif name == 'dlc_eval':
                    state['dlc_results'] = validate_dlc(out)
                    state['region_state'] = 'done'
                    stop('dlc_judge')
                    replica(args.dlc_judge_gpu)
                elif name.startswith('infer_'):
                    bench = name[len('infer_'):]
                    _, _, pred = native_info(native_root(bench, 'infer'), bench)
                    benches[bench].update(state='inferred', prediction_sha256=digest(pred))
                elif name.startswith('judge_'):
                    bench = name[len('judge_'):]
                    if 'will use exact matching' in (logs / f'{name}.log').read_text():
                        raise RuntimeError(f'Unexpected judge fallback: {bench}')
                    collect(bench)
            if any(n.startswith('model') for n in ready):
                for bench in available_jobs(benches, 'infer', args.infer_workers):
                    stage(bench, 'infer')
            if 'general_judge' in ready:
                for bench in available_jobs(benches, 'judge', args.judge_workers):
                    stage(bench, 'judge')
            if state['region_state'] == 'inferred' and 'dlc_judge' in ready:
                state['region_state'] = 'judge'
                start('dlc_eval', [args.eval_python, str(EVAL / 'run_eval.py'), 'dlc', '--stage', 'judge', '--',
                      '--pred', str(out / 'region/dlc.json'), '--base-url', 'http://127.0.0.1:8001/v1',
                      '--model', 'llama3.1-8b', '--api-call-limit', '100000', '--quiet', '--csv'])
            if not any(v['state'] in ('pending', 'infer') for v in benches.values()):
                for name in list(services):
                    if name.startswith('model') or name == 'pool':
                        stop(name)
            if all(v['state'] == 'done' for v in benches.values()):
                stop('general_judge')
            persist()
            if all(v['state'] == 'done' for v in benches.values()) and state['region_state'] in ('done', 'skipped'):
                state['state'] = 'complete'
                break
            time.sleep(2)
    except BaseException as exc:
        state.update(state='failed', error=str(exc))
        state['errors'].append(str(exc))
        raise
    finally:
        # Stop clients before servers so no requests continue into a dead endpoint.
        for name in list(children):
            if name not in services:
                stop(name)
        for name in list(services):
            stop(name)
        persist()
    return 0
