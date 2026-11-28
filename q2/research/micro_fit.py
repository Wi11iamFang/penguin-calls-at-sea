"""Frozen two-factor micro experiment: target alignment and robust fitting."""
from pathlib import Path
import argparse
import json
import hashlib
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from ..__main__ import DIST,CALLS,METRICS
from ..task_audit import threshold_audit

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'results/q2/fusion'

def value(p,x):
    return p[0]/(1+np.exp(p[2]*(np.log(np.asarray(x))-p[1])))

def fit(x,y,robust=False):
    fits=[least_squares(lambda p:value(p,x)-y,[.9,np.log(b),1.5],
        bounds=([0,0,.05],[1,np.log(2048),6]),ftol=1e-10,
        loss='soft_l1' if robust else 'linear',f_scale=.05)
        for b in [32,128,512]]
    ok=[r for r in fits if r.success and np.isfinite(r.cost)]
    if not ok:raise RuntimeError('All starts failed')
    p=min(ok,key=lambda r:r.cost).x
    near=np.minimum(abs(p-np.array([0,0,.05])),abs(p-np.array([1,np.log(2048),6])))<1e-5
    return p,near.tolist()

def run(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    summary=pd.read_csv(SOURCE/'distance_summary.csv')
    target=np.array([[summary[(summary.call==c)&(summary.metric==m)].set_index('distance_m').loc[DIST,'mean'].to_numpy()
                      for m in METRICS] for c in CALLS])
    old=pd.read_csv(SOURCE/'validation_predictions.csv').query("model_id=='M7' and rule=='mean' and split=='interior'")
    predictions=[];parameters=[]
    for direct in [False,True]:
        for robust in [False,True]:
            name=('direct_mean' if direct else 'component_mean')+('_softl1' if robust else '_sse')
            for h,d in enumerate(DIST):
                if d in [4,256]:continue
                kept=DIST!=d
                for k,call in enumerate(CALLS):
                    values=[target[k].mean(0)] if direct else target[k]
                    fitted=[]
                    for j,y in enumerate(values):
                        p,bound=fit(DIST[kept],y[kept],robust);fitted.append(value(p,[d])[0])
                        parameters.append(dict(model_id=name,call=call,held_distance_m=d,component='direct' if direct else METRICS[j],parameters=p.tolist(),near_bounds=bound))
                    pred=float(np.mean(fitted));truth=target[k,:,h].mean()
                    predictions.append(dict(model_id=name,rule='mean',metric='mean',call=call,distance_m=d,
                        observed=truth,prediction=pred,error=pred-truth,status='ok',split='interior',
                        train_distances=','.join(str(int(v)) for v in DIST[kept])))
    frame=pd.DataFrame(predictions)
    base=frame[frame.model_id=='component_mean_sse'].sort_values(['call','distance_m'])
    np.testing.assert_allclose(base.prediction,old.sort_values(['call','distance_m']).prediction,atol=1e-8)
    scores=[];blocks=[]
    for model,g in frame.groupby('model_id'):
        scores.append(dict(model_id=model,n=len(g),mae=g.error.abs().mean(),rmse=np.sqrt(np.mean(g.error**2)),max_abs_error=g.error.abs().max(),bias=g.error.mean()))
        for distance,b in g.groupby('distance_m'):
            blocks.append(dict(model_id=model,distance_m=distance,n=len(b),mae=b.error.abs().mean(),mse=np.mean(b.error**2)))
    frame.to_csv(out/'held_predictions.csv',index=False,float_format='%.12g',lineterminator='\n')
    pd.DataFrame(scores).to_csv(out/'scores.csv',index=False,float_format='%.12g',lineterminator='\n')
    pd.DataFrame(blocks).to_csv(out/'distance_blocks.csv',index=False,float_format='%.12g',lineterminator='\n')
    thresholds,errors=threshold_audit(frame,[.5,.6,.7])
    thresholds.to_csv(out/'threshold_scores.csv',index=False,float_format='%.12g',lineterminator='\n')
    errors.to_csv(out/'threshold_errors.csv',index=False,float_format='%.12g',lineterminator='\n')
    (out/'parameters.json').write_text(json.dumps(parameters,indent=2),encoding='utf-8',newline='\n')
    manifest={'scope':'exploratory historical distance-holdout, same mean target and thresholds','input_sha256':hashlib.sha256((SOURCE/'distance_summary.csv').read_bytes()).hexdigest(),
              'baseline_predictions_sha256':hashlib.sha256((SOURCE/'validation_predictions.csv').read_bytes()).hexdigest(),
              'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'robust_scale':.05,'models_refit_in_isolated_output':True,'production_model_changed':False}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8',newline='\n')
    print(pd.DataFrame(scores).to_string(index=False))
    print(thresholds[['model_id','threshold','tp','fn','fp','tn']].to_string(index=False))


def passing_summary(values, threshold):
    """Descriptive shares of comparison slots, not animal or source probabilities."""
    raw=np.asarray(values,float)
    if raw.ndim!=1 or len(raw)!=300 or np.isinf(raw).any():
        raise ValueError('Expected 300 finite-or-missing comparison positions')
    observed=raw[np.isfinite(raw)]
    if len(observed)==0 or (np.abs(observed)>1).any():
        raise ValueError('Expected at least one valid correlation in [-1,1]')
    h=int(np.sum(observed>=threshold));n=len(observed);missing=300-n
    return dict(observed_mean=float(observed.mean()),valid_comparisons=n,
        missing_comparisons=missing,passing_comparisons=h,observed_passing_share=h/n,
        planned_300_passing_lower=h/300,planned_300_passing_upper=(h+missing)/300)


def comparison_pass_shares(data_dir,out):
    """Keep distribution information; no cross-file matching or binomial CI."""
    data_dir,out=Path(data_dir),Path(out)
    expected=json.loads((ROOT/'q2/expected_inputs.json').read_text(encoding='utf-8'))
    rows=[];sources=[]
    for ci,call in enumerate(CALLS):
        for mi,metric in enumerate(METRICS):
            path=data_dir/f'Data{3+3*mi+ci:02d}_correlation1m_{call}_call_{metric}.csv'
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            if expected.get(path.name)!=digest:raise ValueError(f'Input identity changed: {path.name}')
            table=pd.read_csv(path)
            if table.shape!=(300,7) or list(table.columns)!=[f'{int(d)}m' for d in DIST]:
                raise ValueError('Unexpected propagation table schema')
            sources.append(dict(name=path.name,sha256=digest))
            for col in table:
                for tau in [.5,.6,.7]:
                    rows.append(dict(call=call,metric=metric,distance_m=int(col[:-1]),threshold=tau,
                        **passing_summary(table[col].to_numpy(),tau),
                        scope='descriptive_comparison_share_not_independent_source_or_animal_probability'))
    frame=pd.DataFrame(rows);out.mkdir(parents=True,exist_ok=True)
    frame.to_csv(out/'comparison_pass_shares.csv',index=False,float_format='%.12g',lineterminator='\n')
    (out/'comparison_pass_shares_source.json').write_text(json.dumps(dict(inputs=sources,
        method='direct counts only; no fitting; no cross-file row pairing',
        missing_bounds_assumption='each missing has a defined potential correlation; otherwise stress scenario',
        posthoc=True),indent=2),encoding='utf-8',newline='\n')
    return frame


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'results/q2/micro_fit')
    parser.add_argument('--raw-dir',type=Path,help='Optional original Data03--11 for descriptive passing shares')
    args=parser.parse_args()
    run(args.out)
    if args.raw_dir is not None:comparison_pass_shares(args.raw_dir,args.out)
