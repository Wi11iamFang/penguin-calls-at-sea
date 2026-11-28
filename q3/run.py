"""One-command Q3 reproducibility entry point; never edits source inputs or Q1/Q2."""
from pathlib import Path
import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import time

def main():
    p=argparse.ArgumentParser(); p.add_argument('--joint-bootstrap',type=int,default=300)
    p.add_argument('--time-bootstrap',type=int,default=200); p.add_argument('--report-only',action='store_true')
    p.add_argument('--data',type=Path,help='Path to the original Data02 CSV')
    args=p.parse_args()
    if args.data is not None:
        os.environ['Q3_DATA02'] = str(args.data.resolve())
    root=Path(__file__).resolve().parents[1]; out=root/'results/q3'; out.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    if not args.report_only:
        from .audit import run as audit
        from .joint import run as joint
        from .shared_latency import run as shared_latency
        from .time_intensity import run as timing
        audit(root, out)
        joint(root, out, args.joint_bootstrap)
        shared_latency(out=out/'shared_latency', joint_path=out/'joint_representative.csv')
        timing(root, out, args.time_bootstrap)
    from .figures import run as figures
    from .paper_figures import run as paper_figures
    figures(out)
    paper_figures(out)
    from .report import run as report
    report(root,out)
    manifest={'python':platform.python_version(),'platform':platform.platform(),
        'libraries':{n:importlib.metadata.version(n) for n in ['numpy','pandas','scipy','scikit-learn','statsmodels','matplotlib']},
        'seed':20261126,'joint_bootstrap':args.joint_bootstrap,'time_bootstrap':args.time_bootstrap,
        'input_sha256':json.loads((out/'audit_summary.json').read_text(encoding='utf-8'))['source_sha256'],
        'elapsed_seconds':time.perf_counter()-start,'report_only':args.report_only,
        'source_hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'q3').glob('*.py'))}}
    name='report_manifest.json' if args.report_only else 'run_manifest.json'
    (out/name).write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Q3 analysis and report complete.',flush=True)

if __name__=='__main__': main()
