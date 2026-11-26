"""Optional read-only agreement check against the supplied teammate repository.

No teammate module is needed for ordinary reproduction; this only verifies that
the adapted sigmoid/log-spline/PAVA formulas agree within their training support.
"""
import argparse
import importlib
import json
from pathlib import Path
import sys
import numpy as np
from .fusion import raw_array
from .uncertainty import summary_cells
from .fusion_models import fit_fusion
from .__main__ import DIST,sha


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--peer-root',required=True,type=Path)
    p.add_argument('--data-dir',required=True,type=Path)
    p.add_argument('--out',type=Path,default=Path('results/q2/fusion/peer_agreement.json'))
    args=p.parse_args(); peer=args.peer_root.resolve()/'v5'
    sys.dont_write_bytecode=True
    sys.path[:0]=[str(peer),str(peer/'第四版实验')]
    original=importlib.import_module('propagation_v4')
    means=summary_cells(raw_array(args.data_dir))['mean']
    checks=[]
    for dropped in [None,*DIST[1:-1]]:
        keep=np.ones(7,bool) if dropped is None else DIST!=dropped
        x=DIST[keep]; fitted=original.fit_primary(means[:,:,keep],x)
        query=np.unique(np.r_[np.linspace(x[0],x[-1],101),x])
        for ours,theirs in [('M7','parametric'),('IR_LOG','pava'),('SPLINE_LOG','spline')]:
            reference=original.components(fitted,query,theirs)
            reproduced=np.array([[fit_fusion(ours,x,means[k,j,keep])(query)
                                   for j in range(3)] for k in range(3)])
            delta=float(abs(reproduced-reference).max())
            checks.append(dict(model_id=ours,dropped_distance_m=None if dropped is None else float(dropped),
                               max_absolute_difference=delta,passed=delta<1e-6))
    sources=[peer/'models_acoustic.py',peer/'第三版实验/propagation.py',peer/'第四版实验/propagation_v4.py']
    result=dict(tolerance=1e-6,all_passed=all(c['passed'] for c in checks),checks=checks,
                scope='Full fit and five interior distance folds; endpoints outside training support excluded',
                peer_sources={str(s.relative_to(peer)):sha(s) for s in sources})
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(result,indent=2,ensure_ascii=False))
    if not result['all_passed']:raise AssertionError('Peer implementation comparison failed')


if __name__=='__main__':main()
