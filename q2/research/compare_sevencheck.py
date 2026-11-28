"""Fixed sevencheck cue weights evaluated under the existing functional protocol.

This is a post-hoc comparator, not a new eligible model in the frozen search.
No original candidate, adoption gate, or production model is changed.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .functional import (FrozenM7, read_inputs, make_splits, fit_predict,
                         binary_log_loss, CS, SEED)

ROOT=Path(__file__).resolve().parents[2]
WEIGHT=np.array([1/3,1/2,1/6])


def compare(data,curves,previous,out,draws=5000):
    frame=read_inputs(data)
    parts=FrozenM7(curves).evaluate(frame)
    raw=parts@WEIGHT
    assert np.all(raw[frame.Type.eq('control')]==0)
    y=frame.observed.to_numpy()
    scores=[];comparisons=[];choices=[]
    out.mkdir(parents=True,exist_ok=True)
    for label,group in [('pair','expID'),('track','pair_track')]:
        predicted=np.full(len(frame),np.nan)
        for fold,(train,test) in enumerate(make_splits(frame,group,5),1):
            inner_frame=frame.iloc[train].reset_index(drop=True)
            candidates=[]
            for C in CS:
                inner_prediction=np.full(len(train),np.nan)
                for sub,val in make_splits(inner_frame,group,4):
                    a,b=train[sub],train[val]
                    inner_prediction[val],_=fit_predict(frame.iloc[a],frame.iloc[b],y[a],raw[a],raw[b],C)
                candidates.append((round(float(np.mean((inner_prediction-y[train])**2)),12),C))
            best=min(candidates)[1]
            predicted[test],_=fit_predict(frame.iloc[train],frame.iloc[test],y[train],raw[train],raw[test],best)
            choices.append(dict(validation=label,outer_fold=fold,C=best,
                                inner_brier=min(candidates)[0],candidate='sevencheck_fixed_weights'))
        old=pd.read_csv(previous/label/'oof.csv').sort_values('source_row_1based')
        np.testing.assert_array_equal(old.source_row_1based,frame.source_row_1based)
        np.testing.assert_array_equal(old.observed,y)
        old['p_sevencheck_fixed_weights']=predicted
        old.to_csv(out/f'{label}_oof.csv',index=False,float_format='%.12g',lineterminator='\n')
        for subset in ['all','natural','control']:
            take=np.ones(len(frame),bool) if subset=='all' else frame.Type.eq('call' if subset=='natural' else 'control').to_numpy()
            block=old[take];truth=y[take]
            ids,codes=np.unique(block[group].astype(str),return_inverse=True)
            count=np.bincount(codes);w=np.random.default_rng(SEED+17).multinomial(len(ids),np.ones(len(ids))/len(ids),draws)
            for method in ['base','distance_quad','mean_equal','geometric_equal','softmin_equal','hard_min','selected_weights','sevencheck_fixed_weights']:
                p=block['p_'+method].to_numpy()
                scores.append(dict(validation=label,subset=subset,method=method,n=len(block),
                                   brier=np.mean((p-truth)**2),log_loss=binary_log_loss(truth,p)))
            for reference in ['mean_equal','geometric_equal','selected_weights']:
                a=(block.p_sevencheck_fixed_weights.to_numpy()-truth)**2
                b=(block['p_'+reference].to_numpy()-truth)**2
                difference=a-b
                bootstrap=(w@np.bincount(codes,weights=difference))/(w@count)
                comparisons.append(dict(validation=label,subset=subset,
                    method='sevencheck_fixed_weights',reference=reference,difference=difference.mean(),
                    lower=np.quantile(bootstrap,.025),upper=np.quantile(bootstrap,.975),draws=draws,
                    scope='posthoc_fixed_comparator_on_same_historical_folds'))
    pd.DataFrame(scores).to_csv(out/'scores.csv',index=False,float_format='%.12g',lineterminator='\n')
    pd.DataFrame(comparisons).to_csv(out/'paired_differences.csv',index=False,float_format='%.12g',lineterminator='\n')
    pd.DataFrame(choices).to_csv(out/'choices.csv',index=False,float_format='%.12g',lineterminator='\n')
    manifest=dict(sevencheck_commit='77bf51fc516bc3f1572694007a6855061c15da22',
        comparison='sevencheck weight rule under this branch baseline/preprocessing/folds, not original whole pipeline',
        weights=WEIGHT.tolist(),eligible_in_original_search=False,adoption_gate_changed=False,
        input_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [data,curves]},
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),bootstrap_draws=draws,
        protocol='same outer and inner grouped folds; C tuned only on inner Brier')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8',newline='\n')
    print(pd.DataFrame(scores).query("subset=='all'").to_string(index=False))


if __name__=='__main__':
    compare(ROOT/'q2/research/data/behavior_inputs.csv',ROOT/'results/q2/fusion/fitted_parameters.json',
            ROOT/'results/q2/functional',ROOT/'results/q2/comparison_sevencheck')
