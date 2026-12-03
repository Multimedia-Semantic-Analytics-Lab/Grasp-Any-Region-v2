"""Persistent model worker for region_suite.py; not a separate public CLI."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from region_suite import atomic_json, read_json


def load_items(args, job):
    if args.model_kind == 'gar':
        import gar_infer_bench as impl
        items = impl.load_items(job['bench'], job['anno_file'], job['image_folder'], args.limit)
    else:
        import qwen_base_region_bench as impl
        items = impl.load_items(job['bench'], job['anno_file'], job['image_folder'], args.limit,
                                args.region_prompt, args.class_prompt)
    keys = [str(item['key']) for item in items]
    if not keys or len(set(keys)) != len(keys):
        raise ValueError(f'{job["bench"]}: empty dataset or duplicate sample keys')
    return items


def prepare(args, bench, item):
    if args.model_kind == 'lite':
        import qwen_base_region_bench as lite
        refs = [int(x) for x in re.findall(r'<Prompt(\d+)>', item.get('question') or '')]
        if not item['bboxes'] or any(i >= len(item['bboxes']) for i in refs):
            raise ValueError('Question references an unavailable bounding box')
        content = lite.content_for_item(args, bench, item)
        instruction = next((p['text'] for p in content if p['type'] == 'text'), None)
        if args.region_mode == 'bbox_crop' and args.bbox_crop_prompt == 'original_crop':
            instruction = ''.join(p['text'] if p['type'] == 'text' else '<image>' for p in content)
        return content, instruction
    import gar_infer_bench as gar
    import numpy as np
    from PIL import Image
    with Image.open(item['image_path']) as source:
        image = source.convert('RGB')
    masks = gar.item_masks(bench, item, image)
    # Source region loaders also resize masks to the image grid with nearest interpolation.
    masks = [np.asarray(Image.fromarray(np.asarray(m, dtype=np.uint8)).resize(image.size, Image.Resampling.NEAREST))
             if np.asarray(m).shape != (image.height, image.width) else np.asarray(m) for m in masks]
    if not 1 <= len(masks) <= 5 or any(not m.any() for m in masks):
        raise ValueError('Expected 1 to 5 nonempty masks')
    single = bench in gar.REGION_CAPTION_BENCHES
    instruction = gar.region_caption_instruction(bench, item.get('raw') or {}, args.region_prompt, args.class_prompt) if single else item['question']
    refs = [int(x) for x in re.findall(r'<Prompt(\d+)>', instruction)]
    if any(i >= len(masks) for i in refs):
        raise ValueError('Question references an unavailable mask')
    return (image, masks, instruction, single), instruction


def check_data(args, jobs):
    failed = False
    for job in jobs:
        errors = []
        try:
            items = load_items(args, job)
            for item in items:
                try:
                    prepare(args, job['bench'], item)
                except Exception as exc:
                    errors.append(f'{item["key"]}: {type(exc).__name__}: {exc}')
            print(f'{job["bench"]}: {len(items)} selected, {len(errors)} errors', flush=True)
            for error in errors[:10]:
                print('  ' + error)
            failed |= bool(errors)
        except Exception as exc:
            failed = True
            print(f'{job["bench"]}: {type(exc).__name__}: {exc}', flush=True)
    return int(failed)


class Engine:
    def __init__(self, args):
        import random
        import numpy as np
        import torch
        from transformers import set_seed
        random.seed(args.seed)
        np.random.seed(args.seed)
        set_seed(args.seed)
        self.args = args
        if args.model_kind == 'lite':
            import qwen_base_region_bench as lite
            args.keep_empty_think = lite.resolve_keep_empty_think(Path(args.model_path), args.empty_think)
            args.tokenizer_path = None
            self.model, self.sampling = lite.build_engine(args, 1024)
        elif args.backend == 'hf':
            from inference.hf_inference import GARHF
            self.model = GARHF.from_pretrained(
                args.model_path, image_tokens=args.max_pixels//1024,
                local_files_only=True, trust_remote_code=True)
        else:
            from vllm import LLM
            self.model = LLM(model=args.model_path, trust_remote_code=True, dtype='bfloat16',
                             max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_memory_utilization,
                             max_num_seqs=args.max_num_seqs, enforce_eager=args.enforce_eager, seed=args.seed,
                             limit_mm_per_prompt={'image': 1}, mm_processor_kwargs={'max_pixels': args.max_pixels})

    def infer(self, batch, max_new_tokens):
        args = self.args
        if args.model_kind == 'lite':
            import qwen_base_region_bench as lite
            if args.backend == 'hf':
                self.model['max_new_tokens'] = max_new_tokens
            else:
                self.sampling.max_tokens = max_new_tokens
            return lite.infer_batch(self.model, self.sampling, batch, args.backend)
        if args.backend == 'hf':
            import gar_infer_bench as gar
            outputs = []
            for image, masks, instruction, single in batch:
                prompt = gar.build_region_caption_question(0, self.model.model.roi_output_size**2, instruction) if single else instruction
                outputs.append(self.model.generate(image, masks, prompt, max_new_tokens, single_region=single))
            return outputs
        from vllm import SamplingParams
        from vllm_gar_qwen35.request_utils import build_prompt
        requests = [{'prompt': build_prompt(instruction, len(masks), style='swift'),
                     'multi_modal_data': {'image': {'image': image, 'masks': masks}}}
                    for image, masks, instruction, _ in batch]
        outputs = self.model.generate(requests, SamplingParams(temperature=0, max_tokens=max_new_tokens), use_tqdm=False)
        return [out.outputs[0].text.strip() for out in outputs]


def good(text):
    return isinstance(text, str) and bool(text.strip()) and not text.startswith('Error:')


def read_results(args, job):
    output = Path(job['output'])
    if not args.resume or not output.exists():
        return {}
    data = read_json(output)
    if job['bench'] in ('dlc', 'paradlc'):
        return data
    key_name = 'key' if args.model_kind == 'gar' else '_bench_key'
    return {str(rec[key_name]): rec for rec in data}


def result_text(bench, value):
    return value if bench in ('dlc', 'paradlc') else value.get('model_output', '')


def make_record(args, bench, item, text, instruction):
    if bench in ('dlc', 'paradlc'):
        return text
    rec = dict(item['raw'])
    rec['model_output'] = text
    rec['instruction'] = instruction
    if args.model_kind == 'gar':
        rec['key'] = str(item['key'])
        rec['resolved_image_path'] = item['image_path']
        if bench in ('ferret', 'mdvp'):
            rec['caption'] = text
    else:
        rec['_bench_key'] = str(item['key'])
    return rec


def run_bench(args, job, get_engine):
    bench = job['bench']
    items = load_items(args, job)
    results = read_results(args, job)
    selected_keys = [str(i['key']) for i in items]
    started = time.time()
    state = dict(bench=bench, signature=job['signature'], signature_details=job['signature_details'],
                 selected=len(items), output=job['output'], status='running')

    def save(status='running', error=None):
        values = {key: results[key] for key in selected_keys if key in results}
        # Retain previously completed records when resuming with a smaller --limit.
        ordered = {**values, **{k: v for k, v in results.items() if k not in values}}
        atomic_json(job['output'], ordered if bench in ('dlc', 'paradlc') else list(ordered.values()))
        state.update(status=status, successful=sum(good(result_text(bench, v)) for v in values.values()),
                     failed=sum(not good(result_text(bench, v)) for v in values.values()),
                     elapsed_seconds=round(time.time()-started, 2))
        if error:
            state['error'] = error
        atomic_json(Path(job['output']).with_suffix('.state.json'), state)

    save()
    pending = [i for i in items if not good(result_text(bench, results.get(str(i['key']), {} if bench not in ('dlc', 'paradlc') else '')))]
    print(f'{bench}: {len(items)} selected, {len(pending)} pending', flush=True)
    completed_since_save = 0
    try:
        for start in range(0, len(pending), args.batch_size):
            chunk = pending[start:start+args.batch_size]
            prepared, active = [], []
            for item in chunk:
                try:
                    payload, instruction = prepare(args, bench, item)
                    prepared.append(payload)
                    active.append((item, instruction))
                except Exception as exc:
                    results[str(item['key'])] = make_record(args, bench, item, f'Error: {type(exc).__name__}: {exc}', None)
                    if not args.continue_on_error:
                        raise
            if prepared:
                engine = get_engine()
                try:
                    texts = engine.infer(prepared, job['max_new_tokens'])
                    if len(texts) != len(active):
                        raise RuntimeError('Inference returned an unexpected number of answers')
                except Exception:
                    if not args.continue_on_error:
                        raise
                    # Isolate a bad sample without discarding the rest of the batch.
                    texts = []
                    for payload in prepared:
                        try:
                            texts.append(engine.infer([payload], job['max_new_tokens'])[0])
                        except Exception as exc:
                            texts.append(f'Error: {type(exc).__name__}: {exc}')
                for (item, instruction), text in zip(active, texts):
                    if not good(text):
                        text = text or 'Error: empty model response'
                    results[str(item['key'])] = make_record(args, bench, item, text, instruction)
                if any(not good(text) for text in texts) and not args.continue_on_error:
                    raise RuntimeError('Inference returned failed/empty answers')
            completed_since_save += len(chunk)
            if completed_since_save >= args.save_every:
                save()
                completed_since_save = 0
            print(f'{bench}: {min(start+len(chunk), len(pending))}/{len(pending)} new samples', flush=True)
        success = all(good(result_text(bench, results[k])) for k in selected_keys)
        save('complete' if success else 'failed')
        if bench == 'gar_vqa':
            import gar_infer_bench as gar
            atomic_json(Path(job['output']).with_name('gar_vqa_acc.json'),
                        gar.report_vqa_accuracy([results[k] for k in selected_keys]))
        return success
    except BaseException as exc:
        save('failed', f'{type(exc).__name__}: {exc}')
        raise


def main():
    config = read_json(sys.argv[1])
    args = argparse.Namespace(**config['args'])
    engine = None
    def get_engine():
        nonlocal engine
        if engine is None:
            engine = Engine(args)
        return engine
    failed = False
    for job in config['jobs']:
        try:
            if not run_bench(args, job, get_engine):
                failed = True
        except Exception as exc:
            traceback.print_exc()
            failed = True
            meta = Path(job['output']).with_suffix('.state.json')
            state = read_json(meta) if meta.exists() else {'signature': job['signature']}
            state.update(status='failed', error=f'{type(exc).__name__}: {exc}')
            atomic_json(meta, state)
            if not args.continue_on_error:
                break
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())
