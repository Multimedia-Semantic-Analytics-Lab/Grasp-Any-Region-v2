#!/usr/bin/env python3
"""Run HF bbox students with pooled general inference and independent judges.

This entrypoint preserves the empty think prefix. GAR simple/detailed captions
are generated but not scored. All services are owned by the suite supervisor.
"""
import argparse
from pathlib import Path
import sys

DATASETS = {
    'MMStar': 'ImageMCQDataset', 'HallusionBench': 'ImageYORNDataset',
    'RealWorldQA': 'ImageMCQDataset', 'MathVista_MINI': 'MathVista',
    'OCRBench': 'OCRBench', 'MMMU_DEV_VAL': 'MMMUDataset',
    'AI2D_TEST': 'ImageMCQDataset', 'ChartQA_TEST': 'ImageVQADataset',
    'MMBench_DEV_EN_V11': 'ImageMCQDataset', 'POPE': 'ImageYORNDataset',
    'DocVQA_VAL': 'ImageVQADataset',
}


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('Must be positive')
    return number


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model-path', type=Path, required=True)
    ap.add_argument('--gar-checkpoint', type=Path,
                    help='Original ms-swift GAR checkpoint; model-path must be its sidecar export. '
                         'Uses native region masks and all-1 general masks, never bbox/skip-mask.')
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--keep-empty-think', action='store_true', required=True)
    ap.add_argument('--infer-gpus', default='0,3', help='Initial shared inference replicas')
    ap.add_argument('--infer-gpu', default=None, help='Compatibility alias overriding --infer-gpus')
    ap.add_argument('--region-gpu', default='1', help='Joins inference pool after GAR/DLC inference')
    ap.add_argument('--dlc-judge-gpu', default='2', help='Joins inference pool after DLC scoring')
    ap.add_argument('--general-judge-gpus', default='4,5,6,7')
    ap.add_argument('--vllm-python', default='python3')
    ap.add_argument('--eval-python', default='python3')
    ap.add_argument('--datasets', nargs='+', choices=list(DATASETS), default=list(DATASETS))
    ap.add_argument('--infer-workers', type=positive, default=4, help='Concurrent dataset inference processes')
    ap.add_argument('--judge-workers', type=positive, default=2, help='Concurrent native scoring processes')
    ap.add_argument('--api-nproc', type=positive, default=96, help='Client concurrency per dataset, bounded by pool')
    ap.add_argument('--replica-concurrency', type=positive, default=24)
    ap.add_argument('--judge-nproc', type=positive, default=8)
    ap.add_argument('--pool-port', type=positive, default=8030)
    ap.add_argument('--replica-port', type=positive, default=8003, help='First consecutive replica port')
    ap.add_argument('--skip-region', action='store_true', help='Use all four inference GPUs immediately')
    ap.add_argument('--defer-region-gpu-until', type=Path,
                    help='With --skip-region, reserve region GPU until this JSON has gpu_released=true.')
    ap.add_argument('--resume', action='store_true', help='Validate and resume a dynamic suite output')
    ap.add_argument('--dry-run', action='store_true', help='Print scheduling plan without starting or writing anything')
    ap.add_argument('--resume-general-parallel', action='store_true',
                    help='Legacy migration of an interrupted serial suite; not used for new runs')
    args = ap.parse_args(argv)
    if args.defer_region_gpu_until and not args.skip_region:
        ap.error('--defer-region-gpu-until requires --skip-region')
    if args.resume and args.resume_general_parallel:
        ap.error('--resume and --resume-general-parallel are mutually exclusive')
    if args.dry_run and args.resume_general_parallel:
        ap.error('Legacy migration does not support --dry-run')
    if args.gar_checkpoint and args.resume_general_parallel:
        ap.error('GAR mode does not support legacy migration')
    return args


def main():
    args = parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    if args.resume_general_parallel:
        from resume_general_parallel import resume
        return resume(args)
    from dynamic_hf_suite import run
    return run(args, DATASETS)


if __name__ == '__main__':
    sys.exit(main())
