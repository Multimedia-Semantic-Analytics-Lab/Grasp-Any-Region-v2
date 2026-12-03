"""Build a reproducible teacher SFT mix with original-image + bbox + crop captions."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import random
import re

from PIL import Image
import pyarrow.parquet as pq

BBOX = re.compile(r'<Prompt0>:<bbox>\[([^]]+)\]</bbox>')


def dump(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def pixel_crop_box(box, width, height):
    # The source bbox uses inclusive mask extrema, normalized by image size.
    assert len(box) == 4 and all(0 <= x <= 1 for x in box), box
    x1, y1, x2, y2 = [round(v * s) for v, s in zip(box, [width, height, width, height])]
    assert 0 <= x1 <= x2 < width and 0 <= y1 <= y2 < height, (box, width, height)
    return x1, y1, x2 + 1, y2 + 1  # PIL uses exclusive right/bottom.


def caption_with_crop(row, source, out):
    row = deepcopy(row)
    assert source['extra_info']['n_regions'] == 1
    assert len(row['images']) == 1 and row['images'] == [source['images'][0]['image']]
    prompt = row['messages'][0]['content']
    assert prompt == source['prompt'][0]['content']
    matches = BBOX.findall(prompt)
    assert len(matches) == 1 and prompt.count('<image>') == 1
    boxes = json.loads(source['bboxes'])
    assert len(boxes) == 1
    box = next(iter(boxes.values()))
    normalized = [round(x * 1000) for x in box]
    # The source renderer rounds pixel * (1000 / size), whereas bboxes store
    # pixel / size. Floating-point ties can differ by one normalized unit.
    rendered = [int(x.strip()) for x in matches[0].split(',')]
    assert all(abs(a - b) <= 1 for a, b in zip(rendered, normalized))
    target = out / 'crops' / (row['id'] + '.png')
    with Image.open(row['images'][0]) as im:
        # Match the orientation used to derive source coordinates; no EXIF rotation.
        rectangle = pixel_crop_box(box, *im.size)
        if target.exists():
            # Only atomically completed PNGs are reused in this run's cache.
            with Image.open(target) as old:
                assert old.size == (rectangle[2] - rectangle[0], rectangle[3] - rectangle[1])
                old.verify()
        else:
            image = im.convert('RGB')
            crop = image.crop(rectangle)
            tmp = target.with_suffix('.tmp.png')
            crop.save(tmp, compress_level=1)
            tmp.replace(target)
            crop.close()
            image.close()
        row['metadata']['crop'] = dict(source_image=row['images'][0], source_size=list(im.size),
            normalized_bbox=box, pixel_box_exclusive=list(rectangle), path=str(target))
    row['messages'][0]['content'] = prompt.replace('<image>', 'Original image:\n<image>', 1) + \
        '\nCrop of <Prompt0> from the original image:\n<image>'
    row['images'].append(str(target))
    row['image_metadata'].append(dict(image=str(target), min_pixels=4096, max_pixels=4456448))
    assert sum(m['content'].count('<image>') for m in row['messages']) == len(row['images']) == 2
    return row


def main(args):
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.crop_cache is not None:
        cache = args.crop_cache.resolve()
        cache.mkdir(parents=True, exist_ok=True)
        link = out / 'crops'
        if link.is_symlink():
            assert link.resolve() == cache
        else:
            assert not link.exists(), 'Move existing crop cache before switching locations'
            link.symlink_to(cache, target_is_directory=True)
    (out / 'crops').mkdir(exist_ok=True)
    assert not (out / 'manifest.json').exists(), 'Dataset already finalized; use existing manifest or a new output directory.'
    pools = defaultdict(list)
    with args.labels.open() as f:
        for line in f:
            row = json.loads(line)
            pools[row['metadata']['pool']].append(row)
    rng = random.Random(args.seed)
    for pool in pools:
        pools[pool].sort(key=lambda row: row['id'])
        rng.shuffle(pools[pool])
    quotas = dict(caption_dam=30000, relation=16364, mcq=8182, mirror_qa=5454)
    caption = pools['caption_dam'][:30000]
    others = [row for pool in ('relation', 'mcq', 'mirror_qa') for row in pools[pool][:quotas[pool]]]
    assert len(caption) == len(others) == 30000
    general = [row for pool, rows in pools.items() if pool not in quotas for row in rows]
    assert len(general) == 29081 and all(row['metadata']['teacher'] == 'general' for row in general)
    if args.general_mode == 'repeat':
        for i, row in enumerate(rng.sample(general, 30000 - len(general))):
            row = deepcopy(row)
            row['metadata']['repeated_from'] = row['id']
            row['id'] += f'_repeat_{i:04d}'
            general.append(row)
    sources = pq.read_table(args.caption_source, columns=['images', 'bboxes', 'extra_info', 'prompt']).to_pylist()
    def prepare(row):
        return caption_with_crop(row, sources[row['metadata']['source_row']], out)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        prepared = []
        for i, row in enumerate(executor.map(prepare, caption), 1):
            prepared.append(row)
            if i % 1000 == 0:
                print('CROPS_READY', i, flush=True)
    rows = prepared + others + general
    rng.shuffle(rows)
    assert len({row['id'] for row in rows}) == len(rows)
    image_paths = sorted({p for row in rows for p in row['images']})
    def inspect(path):
        with Image.open(path) as im:
            assert im.width > 0 and im.height > 0
            return path, list(im.size)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        dimensions = dict(executor.map(inspect, image_paths))
    target = out / 'train.jsonl'
    tmp = target.with_suffix('.tmp')
    with tmp.open('w') as f:
        for row in rows:
            assert row['messages'][-1]['role'] == 'assistant' and row['messages'][-1]['content'].strip()
            assert sum(m['content'].count('<image>') for m in row['messages']) == len(row['images'])
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    tmp.replace(target)
    dump(out / 'image_dimensions.json', dimensions)
    manifest = dict(total=len(rows), seed=args.seed, quotas=dict(Counter(row['metadata']['pool'] for row in rows)),
        region=60000, region_caption=30000, region_other=30000, general=len(general),
        general_unique=29081, general_repeats=len(general)-29081, general_mode=args.general_mode,
        source=str(args.labels.resolve()), source_sha256=sha256(args.labels),
        caption_source=str(args.caption_source.resolve()), caption_source_sha256=sha256(args.caption_source),
        train_sha256=sha256(target), cropped_captions=len(prepared), image_count=len(image_paths),
        crop_cache=str((out / 'crops').resolve()),
        crop_contract='original image first, exact original bbox in text, inclusive-source-bbox crop second; no padding',
        excluded='All non-ok teacher records; no teacher answer text is rewritten.')
    dump(out / 'manifest.json', manifest)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--labels', type=Path, required=True)
    parser.add_argument('--caption-source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--general-mode', choices=['repeat', 'unique'], required=True)
    parser.add_argument('--crop-cache', type=Path)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--workers', type=int, default=16)
    main(parser.parse_args())
