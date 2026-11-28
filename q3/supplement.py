"""Run the three Q3 supplementary experiments, preserving the original release."""
import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import time
from pathlib import Path
from .supplement_common import REPO, OUT, write_protocol

def main():
    a=argparse.ArgumentParser();a.add_argument('--joint-bootstrap',type=int,default=300)
    a.add_argument('--bootstrap',type=int,default=200);a.add_argument('--summarize-only',action='store_true')
    a.add_argument('--data',type=Path,help='Path to the original Data02 CSV')
    args=a.parse_args()
    if args.data is not None:
        os.environ['Q3_DATA02'] = str(args.data.resolve())
    start=time.perf_counter()
    if not args.summarize_only:
        write_protocol()
        from .supplement_joint import run as joint
        from .supplement_intensity import run as intensity
        from .supplement_time import run as timing
        joint(out=OUT/'joint',bootstrap=args.joint_bootstrap)
        intensity(out=OUT/'intensity',bootstrap=args.bootstrap)
        timing(out=OUT/'time',bootstrap=args.bootstrap)
    from .supplement_validate import run as validate
    validate()
    from .supplement_report import run as report
    report()
    m={'python':platform.python_version(),'versions':{k:importlib.metadata.version(k) for k in ['numpy','scipy','pandas','scikit-learn','statsmodels','matplotlib']},
       'elapsed_seconds':time.perf_counter()-start,'summarize_only':args.summarize_only,
       'joint_bootstrap':args.joint_bootstrap,'time_intensity_bootstrap':args.bootstrap,
       'source_hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (REPO/'q3').glob('supplement*.py')}}
    (OUT/('summary_manifest.json' if args.summarize_only else 'run_manifest.json')).write_text(json.dumps(m,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Supplementary experiments complete.',flush=True)

if __name__=='__main__':main()
