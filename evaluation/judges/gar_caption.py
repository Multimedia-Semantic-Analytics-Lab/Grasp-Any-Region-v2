#!/usr/bin/env python3
"""Judge existing GAR captions with the original multimodal GPT-4o protocol."""
import argparse
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import uuid

import numpy as np
import openai
from PIL import Image
from pycocotools import mask as mask_utils

EVAL = Path(__file__).resolve().parents[1]
ANNOTATIONS = Path(os.environ.get('GAR_BENCH_ANNOTATIONS', EVAL.parent / 'data/benchmarks/GAR-Bench/annotations'))
PROMPTS_FILE = EVAL / 'GAR-Bench' / 'gar_caption_prompts.json'
from common import AZURE_OPENAI_API_KEY, AZURE_OPENAI_API_VERSION, AZURE_OPENAI_ENDPOINT, GPT4O_MODEL


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    temp = path.with_suffix('.tmp')
    with temp.open('x') as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)


def image_part(image):
    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    # Retain the original evaluator's data URL and PNG encoding convention.
    return {'type': 'image_url', 'image_url': {
        'url': 'data:image/jpeg;base64,' + base64.b64encode(buffer.getvalue()).decode()}}


def messages(item, prompt):
    with Image.open(ANNOTATIONS / item['image']) as image:
        arr = np.array(image)
        content = [{'type': 'text', 'text': '\n1. The original image:\n'}, image_part(image)]
    for index, rle in enumerate(item['mask_rles']):
        mask = mask_utils.decode(rle).astype(np.uint8)
        assert mask.shape == arr.shape[:2]
        coords = np.argwhere(mask)
        assert len(coords), 'Empty mask'
        y0, x0 = coords.min(axis=0)
        y1, x1 = coords.max(axis=0) + 1
        w, h = x1 - x0, y1 - y0
        xc, yc = x0 + w / 2, y0 + h / 2
        w, h = max(w, 56), max(h, 56)
        x0, y0 = int(xc - w / 2), int(yc - h / 2)
        crop = (slice(max(y0-h, 0), min(y0+2*h, arr.shape[0])),
                slice(max(x0-w, 0), min(x0+2*w, arr.shape[1])))
        content.extend([
            {'type': 'text', 'text': f'\n{2*index+2}. <Prompt{index}>:\n'},
            image_part(Image.fromarray(arr[crop])),
            {'type': 'text', 'text': f'\n{2*index+3}. The mask of <Prompt{index}>:\n'},
            image_part(Image.fromarray(mask[crop] * 255)),
        ])
    content.append({'type': 'text', 'text': prompt.format(**item)})
    return [{'role': 'user', 'content': content}]


def load_predictions(path, mode):
    annotation = ANNOTATIONS / ('GAR-Bench-Caption-' + mode.title() + '.json')
    data = json.loads(path.read_text())
    truth = json.loads(annotation.read_text())
    assert len(data) == len(truth) == (97 if mode == 'simple' else 107)
    fields = set(truth[0])
    assert all(set(item) == fields for item in truth)
    def identity(item):
        return json.dumps({k: item[k] for k in sorted(fields)}, sort_keys=True)
    assert Counter(map(identity, data)) == Counter(map(identity, truth)), (path, 'annotation coverage mismatch')
    for index, item in enumerate(data):
        assert (ANNOTATIONS / item['image']).is_file(), (path, index, 'missing image')
        output = item['model_output']
        assert isinstance(output, str) and output.strip(), (path, index, 'empty prediction')
        assert not any(x in output for x in ['<think>', '</think>', 'Failed to obtain answer']), (path, index)
    return data, annotation


def run(args):
    manifest = json.loads(args.manifest.read_text())
    prepared = []
    for entry in manifest['models']:
        for mode in ('simple', 'detailed'):
            source = Path(entry['prediction_dir']) / f'gar_{mode}.json'
            data, annotation = load_predictions(source, mode)
            prepared.append((entry, mode, source, data, annotation))
    if args.preflight:
        print(json.dumps({'models': len(manifest['models']), 'predictions': sum(len(x[3]) for x in prepared)}))
        return
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / 'manifest.json', manifest)
    prompts = json.loads(PROMPTS_FILE.read_text())
    config = {'base_url': AZURE_OPENAI_ENDPOINT, 'api_version': AZURE_OPENAI_API_VERSION,
              'ak': AZURE_OPENAI_API_KEY, 'model_name': GPT4O_MODEL, 'max_tokens': 1000}
    client = openai.AzureOpenAI(
        azure_endpoint=config['base_url'], api_version=config['api_version'],
        api_key=os.environ.get('GAR_JUDGE_API_KEY') or config['ak'],
        timeout=120, max_retries=0)
    summary = {'state': 'running', 'judge': config['model_name'], 'results': [], 'errors': []}
    save(args.output / 'summary.json', summary)
    try:
        for entry, mode, source, data, annotation in prepared:
            dest = args.output / entry['id'] / mode
            dest.mkdir(parents=True)
            prompt = prompts[mode]
            original_hash = digest(source)
            save(dest / 'provenance.json', {
                'model': entry, 'prediction_file': str(source.resolve()),
                'prediction_sha256': original_hash, 'annotation_sha256': digest(annotation),
                'prompt_resource_sha256': digest(PROMPTS_FILE), 'judge': config['model_name'],
                'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
                'min_box_w': 56, 'min_box_h': 56, 'max_tokens': config['max_tokens'],
            })

            def judge(pair):
                index, item = pair
                request = messages(item, prompt)
                response = client.chat.completions.create(
                    model=config['model_name'], messages=request, max_tokens=config['max_tokens'],
                    extra_body={'thinking': {'include_thoughts': True}},
                    extra_headers={'X-TT-LOGID': uuid.uuid4().hex})
                raw = response.choices[0].message.content
                record = {'index': index, 'response_model': response.model, 'eval_result': raw,
                          'response_id': response.id, 'finish_reason': response.choices[0].finish_reason,
                          'request_sha256': hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()}
                save(dest / f'{index:03d}.json', record)
                assert response.model == config['model_name'], 'Judge model identity mismatch'
                assert raw in ('True', 'False'), f'Noncanonical judge output at {index}'
                return {**item, 'eval_result': raw}

            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                results = list(pool.map(judge, enumerate(data)))
            assert digest(source) == original_hash, 'Source prediction changed'
            save(dest / 'eval.json', results)
            correct = sum(x['eval_result'] == 'True' for x in results)
            result = {'model': entry['id'], 'mode': mode, 'correct': correct, 'total': len(results),
                      'accuracy': correct / len(results), 'percent': correct / len(results) * 100,
                      'output': str(dest.resolve()), 'prediction_sha256': original_hash}
            summary['results'].append(result)
            save(args.output / 'summary.json', summary)
            print(json.dumps(result), flush=True)
        summary['state'] = 'complete'
    except BaseException as exc:
        summary['state'] = 'failed'
        # Do not serialize exception text that might contain authentication details.
        summary['errors'].append({'type': type(exc).__name__, 'status_code': getattr(exc, 'status_code', None)})
        raise
    finally:
        summary['updated_at'] = datetime.now(timezone.utc).isoformat()
        save(args.output / 'summary.json', summary)
        client.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--preflight', action='store_true')
    run(parser.parse_args())
