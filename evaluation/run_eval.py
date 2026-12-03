#!/usr/bin/env python3
"""Dispatch GAR-v2/GAR-Lite region evaluation to bundled implementations."""
import argparse
from pathlib import Path
import runpy
import sys
ROOT=Path(__file__).resolve().parent

def main():
    # Batch inference uses --benches; positional tasks also expose explicit judging.
    if any(arg == '--benches' or arg.startswith('--benches=') for arg in sys.argv[1:]):
        sys.path.insert(0, str(ROOT / 'shared'))
        from region_suite import main as suite_main
        return suite_main()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bench',choices=['gar','gar_vqa','gar_simple','gar_detailed','dlc','paradlc','ferret','mdvp','lvis','paco'])
    parser.add_argument('--stage',choices=['infer','infer_gar_ckpt','judge'],default='infer')
    parser.add_argument('--model-kind',choices=['gar','lite'])
    args,rest=parser.parse_known_args()
    if rest[:1]==['--']:rest=rest[1:]
    if args.stage=='judge':
        if args.bench in ['ferret','mdvp','lvis','paco']:
            script=ROOT/'judges/region.py';rest=['--bench',args.bench,*rest]
        elif args.bench in ['dlc','paradlc']:
            script=ROOT/'judges/dlc.py'
        else:
            script=ROOT/'judges/gar_caption.py'
    else:
        kind=args.model_kind or ('gar' if args.stage=='infer_gar_ckpt' or '--checkpoint' in rest else 'lite')
        script=ROOT/'shared'/('gar_infer_bench.py' if kind=='gar' else 'qwen_base_region_bench.py')
        if '--bench' not in rest:rest=['--bench',args.bench,*rest]
    sys.path.insert(0,str(script.parent));sys.argv=[str(script),*rest]
    runpy.run_path(str(script),run_name='__main__')

if __name__=='__main__':sys.exit(main())
