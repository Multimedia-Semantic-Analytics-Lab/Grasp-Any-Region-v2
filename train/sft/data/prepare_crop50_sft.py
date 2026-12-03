"""Keep the exact SFT sample set and prepare caption/relation crop candidates."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
import re
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image
if __package__:
    from .prepare_teacher_coldstart import dump, sha256, pixel_crop_box
else:
    from prepare_teacher_coldstart import dump, sha256, pixel_crop_box


def main(a):
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    assert not (out/'manifest.json').exists(), 'Use a new output directory'
    (out/'crops').mkdir(exist_ok=True)
    rows = [json.loads(s) for s in a.source.open()]
    if not rows or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Source must contain nonempty rows with unique IDs')
    old_dimensions = json.loads(a.dimensions.read_text())
    sources = {}
    for r in rows:
        if r['metadata']['pool'] not in ('caption_dam', 'relation'):
            continue
        path = r['metadata']['source_file']
        if path not in sources:
            sources[path] = pq.read_table(path, columns=['prompt','images','bboxes']).to_pylist()

    def prepare(row):
        row = deepcopy(row)
        pool = row['metadata']['pool']
        existing_caption_crop = row['images'][1] if pool == 'caption_dam' else None
        row['crop_candidates'] = []
        if pool not in ('caption_dam', 'relation'):
            return row, {}
        src = sources[row['metadata']['source_file']][row['metadata']['source_row']]
        row['messages'][0]['content'] = src['prompt'][0]['content']
        row['images'] = [src['images'][0]['image']]
        row.pop('image_metadata', None)
        row['metadata'].pop('crop', None)
        dims = {}
        boxes = json.loads(src['bboxes'])
        assert (len(boxes) == 1 if pool == 'caption_dam' else 1 <= len(boxes) <= 5)
        if existing_caption_crop is not None:
            box = next(iter(boxes.values()))
            dims[row['images'][0]] = old_dimensions[row['images'][0]]
            rect = pixel_crop_box(box, *dims[row['images'][0]])
            assert Path(existing_caption_crop).is_file()
            assert old_dimensions.get(existing_caption_crop, [rect[2]-rect[0],rect[3]-rect[1]]) == [rect[2]-rect[0],rect[3]-rect[1]]
            dims[existing_caption_crop] = [rect[2]-rect[0],rect[3]-rect[1]]
            row['crop_candidates'].append(dict(region='Prompt0',path=existing_caption_crop,
                normalized_bbox=box,pixel_box_exclusive=list(rect)))
            return row, dims
        with Image.open(row['images'][0]) as original:
            dims[row['images'][0]] = list(original.size)
            image = original.convert('RGB')
            try:
                # Source keys are teacher Prompt token IDs (248077, 248078),
                # ordered exactly as Prompt0/Prompt1 in the student prompt.
                for index, (name, box) in enumerate(sorted(boxes.items(),key=lambda kv:int(kv[0]))):
                    label = f'Prompt{index}'
                    match=re.search(r'<'+label+r'>:<bbox>\[([^]]+)\]</bbox>',row['messages'][0]['content'])
                    assert match, (row['id'],label)
                    rendered=[int(v.strip()) for v in match.group(1).split(',')]
                    assert all(abs(a-b)<=1 for a,b in zip(rendered,[round(v*1000) for v in box]))
                    target = (Path(existing_caption_crop) if existing_caption_crop is not None
                              else out/'crops'/f"{row['id']}_{label}.png")
                    rect = pixel_crop_box(box, *image.size)
                    if target.exists():
                        with Image.open(target) as crop:
                            assert crop.size == (rect[2]-rect[0],rect[3]-rect[1])
                            crop.verify()
                    else:
                        crop = image.crop(rect)
                        try:
                            temp = target.with_suffix('.tmp.png')
                            crop.save(temp, compress_level=1)
                            temp.replace(target)
                        finally:
                            crop.close()
                    dims[str(target)] = [rect[2]-rect[0],rect[3]-rect[1]]
                    row['crop_candidates'].append(dict(region=label,path=str(target),
                        normalized_bbox=box,pixel_box_exclusive=list(rect)))
            finally:
                image.close()
        return row, dims

    prepared, dimensions = [], {}
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for i, (row, dims) in enumerate(pool.map(prepare, rows), 1):
            prepared.append(row); dimensions.update(dims)
            if i % 1000 == 0: print('PREPARED', i, flush=True)
    # Reuse the previously verified dimensions for unchanged images.
    old = json.loads(a.dimensions.read_text())
    for row in prepared:
        for path in row['images']:
            if path not in dimensions:
                dimensions[path] = old[path]
    path = out/'train.jsonl'
    with path.with_suffix('.tmp').open('w') as f:
        for row in prepared:
            assert sum(m['content'].count('<image>') for m in row['messages']) == len(row['images'])
            f.write(json.dumps(row, ensure_ascii=False)+'\n')
    path.with_suffix('.tmp').replace(path)
    dump(out/'image_dimensions.json', dimensions)
    counts = Counter(r['metadata']['pool'] for r in rows)
    region_count = sum(counts[k] for k in ('caption_dam', 'relation', 'mcq', 'mirror_qa'))
    dump(out/'manifest.json',dict(total=len(rows),region=region_count,region_caption=counts['caption_dam'],
        region_other=region_count-counts['caption_dam'],general=len(rows)-region_count,
        general_repeats=sum('repeated_from' in r['metadata'] for r in rows),quotas=dict(counts),
        source=str(a.source.resolve()),source_sha256=sha256(a.source),train_sha256=sha256(path),
        crop_probability=0.5,crop_sampling='independent Bernoulli on each dataset read',
        crop_pools=['caption_dam','relation'],crop_candidates=sum(len(r['crop_candidates']) for r in prepared),
        caption_image_order=['original','Prompt0 crop'],
        relation_image_order=['original','Prompt0 crop','Prompt1 crop','...all actual regions'],
        no_crop_contract='original source prompt and original image; bbox retained',crop_pad=0))
    print('DATA_COMPLETE', flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--dimensions',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--workers',type=int,default=16)
    main(p.parse_args())
