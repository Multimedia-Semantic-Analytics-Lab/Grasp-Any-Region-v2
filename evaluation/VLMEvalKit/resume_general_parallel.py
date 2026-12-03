"""Resume an interrupted hf-suite using independent per-dataset workers."""
import copy
import json
import math
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import time
import urllib.request
from datetime import datetime, timezone

EVAL = Path(__file__).resolve().parents[3]
WORKSPACE = EVAL.parent.parent


def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2) + '\n')
    tmp.replace(path)


def resume(args):
    import pandas as pd
    out = args.output.resolve()
    model = args.model_path.resolve()
    state = json.loads((out / 'suite.json').read_text())
    if state.get('scheduler') == 'dynamic-v1':
        raise RuntimeError('Use --resume for a dynamic suite, not legacy migration')
    if Path(state['model']).resolve() != model or not state['keep_empty_think']:
        raise RuntimeError('Resume model/template mismatch')
    for job in state['jobs'].values():
        proc = Path('/proc') / str(job['pid'])
        if proc.exists() and (proc / 'stat').read_text().split()[2] != 'Z':
            raise RuntimeError(f"Previous suite job still alive: {job['pid']}")
    root = out / 'general' / model.name
    original = json.loads((root / 'status.json').read_text())
    cfg = json.loads((out / 'general_config.json').read_text())
    selected = list(cfg['data'])
    completed = {k for k, v in original['datasets'].items()
                 if v.get('status') == 'done' and v.get('metrics')}
    priority = ['MMMU_DEV_VAL', 'DocVQA_VAL', 'POPE', 'MMBench_DEV_EN_V11',
                'AI2D_TEST', 'ChartQA_TEST']
    pending = [k for k in priority + selected if k in selected and k not in completed]
    pending = list(dict.fromkeys(pending))
    if not pending:
        raise RuntimeError('No incomplete datasets to resume')
    for port in (8003, 8004, 8005, 8006, 8020):
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', port))
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')
    work = out / f'general_parallel_{stamp}'
    work.mkdir()
    save(work / 'previous_suite.json', state)
    save(work / 'previous_status.json', original)
    archive = root / original['eval_id']
    merged = copy.deepcopy(original)
    merged['eval_id'] = f'T{stamp}'
    merged['parallel_work_dir'] = str(work)
    merged['datasets'] = {k: v for k, v in merged['datasets'].items() if k in completed}
    final_dir = root / merged['eval_id']
    shutil.copytree(archive, final_dir)
    state.update(state='running', pid=os.getpid(), jobs={}, errors=[],
                 resumed_at=stamp, parallel_work_dir=str(work), general_results=merged['datasets'])
    state.pop('error', None)
    env = dict(os.environ, PYTHONUNBUFFERED='1', HF_HUB_OFFLINE='1',
               NO_PROXY='127.0.0.1,localhost,::1', no_proxy='127.0.0.1,localhost,::1',
               OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', TOKENIZERS_PARALLELISM='false',
               VLLM_WORKER_MULTIPROC_METHOD='spawn', VLLM_USE_DEEP_GEMM='0',
               VLLM_DISABLED_KERNELS='deep_gemm',
               LMUData=str(EVAL / 'data/general_vlmeval'), LOCAL_LLM='qwen25_72b_judge',
               OPENAI_API_BASE='http://127.0.0.1:8020/v1/chat/completions',
               OPENAI_API_KEY='EMPTY', LMDEPLOY_API_KEY='EMPTY', PRED_FORMAT='xlsx', EVAL_FORMAT='csv')
    for key in ('WORLD_SIZE', 'RANK', 'LOCAL_RANK', 'BOYUE', 'BOYUE_API_BASE',
                'BOYUE_API_KEY', 'MMEVAL_ROOT', 'EVAL_PROXY'):
        env.pop(key, None)
    children = {}

    def persist():
        state['updated_at'] = datetime.now(timezone.utc).isoformat()
        save(out / 'suite.json', state)
        save(final_dir / 'status.json', merged)
        # Replace only the latest links; the original run directory stays intact.
        for artifact in final_dir.iterdir():
            if artifact.is_file() and not artifact.name.endswith('.lock'):
                dst = root / artifact.name
                if dst.is_symlink() or not dst.exists():
                    tmp = root / (artifact.name + '.parallel-link')
                    tmp.unlink(missing_ok=True)
                    tmp.symlink_to(artifact)
                    tmp.replace(dst)

    def start(name, command, extra=None):
        with (work / f'{name}.log').open('w') as log:
            p = subprocess.Popen(command, cwd=WORKSPACE, env={**env, **(extra or {})},
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True)
        children[name] = p
        state['jobs'][name] = dict(pid=p.pid, command=command, state='running')
        persist()
        return p

    def stop(name):
        p = children[name]
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGTERM)
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
        if state['jobs'][name]['state'] == 'running':
            state['jobs'][name].update(state='stopped', exit_code=p.returncode)

    def ready(name, port, alias):
        deadline = time.monotonic() + 900
        while time.monotonic() < deadline:
            if children[name].poll() is not None:
                raise RuntimeError(f'{name} exited; inspect {work}/{name}.log')
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{port}/v1/models', timeout=3) as r:
                    if alias in [v['id'] for v in json.load(r)['data']]:
                        return
            except (OSError, ValueError):
                pass
            time.sleep(3)
        raise RuntimeError(f'{name} readiness timed out')

    def interrupt(signum, frame):
        raise KeyboardInterrupt(f'signal {signum}')

    signal.signal(signal.SIGTERM, interrupt)
    active = {}
    try:
        serve = [args.vllm_python, '-m', 'vllm.entrypoints.openai.api_server']
        for gpu in range(4):
            start(f'model{gpu}', serve + ['--model', str(model), '--served-model-name', model.name,
                  '--host', '127.0.0.1', '--port', str(8003 + gpu), '--dtype', 'bfloat16',
                  '--default-chat-template-kwargs', '{"enable_thinking": false}',
                  '--allowed-local-media-path', str(WORKSPACE), '--max-model-len', '32768',
                  '--max-num-seqs', '32', '--max-num-batched-tokens', '8192',
                  '--gpu-memory-utilization', '0.45', '--enforce-eager'],
                  {'CUDA_VISIBLE_DEVICES': str(gpu)})
        start('judge', ['bash', str(EVAL / 'scripts/general/serve_general_judge.sh')],
              {'CUDA_VISIBLE_DEVICES': '4,5,6,7', 'JUDGE_PYTHON': args.vllm_python})
        for gpu in range(4):
            ready(f'model{gpu}', 8003 + gpu, model.name)
        ready('judge', 8020, 'qwen25_72b_judge')
        while pending or active:
            for gpu in range(4):
                if gpu in active or not pending:
                    continue
                bench = pending.pop(0)
                bench_work = work / bench
                seed = bench_work / model.name
                seed.mkdir(parents=True)
                (seed / archive.name).symlink_to(archive, target_is_directory=True)
                shard = copy.deepcopy(cfg)
                shard['data'] = {bench: cfg['data'][bench]}
                shard['model'][model.name]['api_base'] = f'http://127.0.0.1:{8003 + gpu}/v1/chat/completions'
                config = work / f'{bench}.json'
                save(config, shard)
                start(bench, [args.eval_python, str(WORKSPACE / 'VLMEvalKit/run.py'),
                      '--config', str(config), '--mode', 'all', '--work-dir', str(bench_work),
                      '--reuse', '--reuse-aux', 'all', '--api-nproc', '24',
                      '--judge', 'qwen25_72b_judge', '--judge-base-url', 'http://127.0.0.1:8020/v1',
                      '--judge-key', 'EMPTY', '--judge-api-nproc', '8'])
                active[gpu] = bench
            for gpu, bench in list(active.items()):
                code = children[bench].poll()
                if code is None:
                    continue
                del active[gpu]
                state['jobs'][bench].update(state='done' if code == 0 else 'failed', exit_code=code)
                try:
                    if code:
                        raise RuntimeError(f'exit {code}')
                    shard_root = work / bench / model.name
                    status = json.loads((shard_root / 'status.json').read_text())
                    item = status['datasets'][bench]
                    if item['status'] != 'done' or not item.get('metrics') or not all(math.isfinite(v) for v in item['metrics'].values()):
                        raise RuntimeError('Incomplete metrics')
                    table = pd.read_excel(shard_root / item['prediction_file'], keep_default_na=False)
                    texts = table.prediction.fillna('').astype(str)
                    if not table['index'].is_unique or texts.str.strip().eq('').any() or texts.str.contains(r'Failed to obtain answer|</?think>').any():
                        raise RuntimeError('Invalid predictions')
                    if 'will use exact matching' in (work / f'{bench}.log').read_text():
                        raise RuntimeError('Judge fell back to exact matching')
                    for artifact in (shard_root / status['eval_id']).iterdir():
                        if artifact.is_file() and artifact.name.startswith(model.name + '_'):
                            shutil.copy2(artifact, final_dir / artifact.name)
                    merged['datasets'][bench] = item
                    state['general_results'] = merged['datasets']
                except Exception as exc:
                    state['errors'].append(f'{bench}: {exc}')
                    state['jobs'][bench]['state'] = 'failed'
                persist()
            for name in ['judge'] + [f'model{g}' for g in range(4)]:
                if children[name].poll() is not None:
                    raise RuntimeError(f'Server exited: {name}')
            if pending or active:
                time.sleep(10)
        state['state'] = 'complete' if not state['errors'] and set(selected) <= set(merged['datasets']) else 'failed'
    except BaseException as exc:
        state.update(state='failed', error=str(exc))
        raise
    finally:
        for name in children:
            stop(name)
        persist()
    return 0 if state['state'] == 'complete' else 1
