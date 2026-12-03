"""Collect headline numbers of VLMEvalKit runs into one table.

usage: python collect_vlmeval.py [--work-dir DIR] [--models A B ...]
"""
import argparse
import glob
import json
import os

import pandas as pd

DATASETS = [
    'MMBench_DEV_EN_V11', 'MMStar', 'MMMU_DEV_VAL', 'OCRBench', 'AI2D_TEST', 'ChartQA_TEST',
    'DocVQA_VAL', 'HallusionBench', 'POPE', 'MathVista_MINI', 'RealWorldQA',
]
# (row selector, column) of the headline metric; None = first row / 'Overall'
HEADLINE = {
    'MMMU_DEV_VAL': ('validation', 'Overall'),
    'HallusionBench': ('Overall', 'Avg'),
    'MathVista_MINI': ('Overall', 'acc'),
}


def find_result(model_dir, model, ds):
    pats = [f'{model}_{ds}_acc.*', f'{model}_{ds}_score.*', f'{model}_{ds}_*_score.*', f'{model}_{ds}_*_acc.*']
    for p in pats:
        hits = [h for h in glob.glob(os.path.join(model_dir, p)) if h.endswith(('.csv', '.json', '.xlsx'))]
        if hits:
            return max(hits, key=os.path.getmtime)
    return None


def headline(path, ds):
    if path.endswith('.json'):
        d = json.load(open(path))
        for k in ('Final Score Norm', 'Overall', 'overall'):
            if k in d:
                return float(d[k])
        return None
    df = pd.read_csv(path) if path.endswith('.csv') else pd.read_excel(path)
    row_key, col = HEADLINE.get(ds, (None, 'Overall'))
    if row_key is not None:
        df = df[df.iloc[:, 0].astype(str) == row_key]
    if col not in df.columns:
        col = next((c for c in ('Overall', 'acc', 'Acc', 'F1') if c in df.columns), df.columns[1])
    v = float(df[col].iloc[0])
    return v * 100 if v <= 1.0 else v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work-dir', default='./evaluation/VLMEvalKit/outputs_gar_cmp')
    ap.add_argument('--models', nargs='+', default=['Qwen3.5-4B-base_local', 'Qwen3.5-4B-GAR-ck10712_local'])
    args = ap.parse_args()

    table = {}
    for m in args.models:
        col = {}
        for ds in DATASETS:
            p = find_result(os.path.join(args.work_dir, m), m, ds)
            col[ds] = round(headline(p, ds), 1) if p else None
        table[m] = col
    df = pd.DataFrame(table)
    if len(args.models) == 2:
        df['delta'] = (df[args.models[1]] - df[args.models[0]]).round(1)
    print(df.to_markdown())


if __name__ == '__main__':
    main()
