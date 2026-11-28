"""Independent acceptance checks for supplementary analyses and preservation."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from .supplement_common import data, OUT, REPO, splits

def run(require_complete=True):
    checks=[]
    def check(name,value,**detail): checks.append(dict(check=name,passed=bool(value),**detail))
    d=data(); check('source_278_rows_139_pairs',len(d)==278 and d.expID.nunique()==139)
    old=json.loads((OUT/'preexisting_manifest.json').read_text(encoding='utf-8'))
    for name,sha in old.items():
        p=REPO/name
        raw=p.read_bytes() if p.is_file() else b''
        if p.suffix=='.csv':
            raw=raw.replace(b'\r\n',b'\n')
        check('preserved:'+name,p.is_file() and hashlib.sha256(raw).hexdigest()==sha)
    shared=pd.read_csv(OUT/'shared_outer_folds.csv')
    check('shared_folds_one_per_experiment',shared.groupby('expID').fold.nunique().eq(1).all())
    check('shared_folds_full_coverage',len(shared)==278 and set(shared.csv_line)==set(d.csv_line))
    for f,(tr,te) in enumerate(splits(d)):
        check(f'outer_{f}_no_pair_overlap',set(d.iloc[tr].expID).isdisjoint(d.iloc[te].expID))
        check(f'outer_{f}_saved_members',set(shared[shared.fold==f].csv_line)==set(d.iloc[te].csv_line))
        dd=d.iloc[tr].reset_index(drop=True)
        for j,(a,b) in enumerate(splits(dd,3,inner=True)):
            check(f'inner_{f}_{j}_no_pair_overlap',set(dd.iloc[a].expID).isdisjoint(dd.iloc[b].expID))
    for group in ['joint','intensity','time']:
        check('module_exists:'+group,(REPO/f'q3/supplement_{group}.py').exists())
        if require_complete: check('results_exist:'+group,(OUT/group).exists() and len(list((OUT/group).glob('*.csv')))>0)
    probs=[f'p_{i:03b}' for i in range(8)]
    for p in OUT.rglob('*.csv'):
        t=pd.read_csv(p)
        if set(probs)<=set(t):
            x=t[probs].to_numpy(float)
            check('simplex:'+str(p.relative_to(OUT)),np.isfinite(x).all() and np.all(x>=0) and np.all(x<=1) and np.allclose(x.sum(axis=1),1))
        if {'p60','rmst60_s'}<=set(t):
            check('time_bounds:'+str(p.relative_to(OUT)),t.p60.between(0,1).all() and t.rmst60_s.between(0,60).all())
        if 'csv_line' in t and 'expID' in t:
            pairs=d.set_index('csv_line').expID
            valid=t.csv_line.isin(pairs.index)
            check('row_trace:'+str(p.relative_to(OUT)),valid.all() and np.array_equal(t.expID.to_numpy(),t.csv_line.map(pairs).to_numpy()))
    # Recompute complete-state losses and train-only choices, independently of optimizers.
    for validation in ['pair','track']:
        folder=OUT/'joint';oo=pd.read_csv(folder/f'{validation}_oof.csv');scores=pd.read_csv(folder/'scores.csv')
        fs=pd.read_csv(folder/f'{validation}_folds.csv');inner=pd.read_csv(folder/f'{validation}_inner_folds.csv')
        check(f'{validation}_one_fold_per_pair',fs.groupby('expID').fold.nunique().eq(1).all())
        if validation=='pair':check('joint_shared_outer_folds',fs.set_index('csv_line').fold.sort_index().equals(shared.set_index('csv_line').fold.sort_index()))
        else:check('track_no_track_overlap',fs.groupby('pair_track').fold.nunique().eq(1).all())
        for f in range(5):
            innerids=inner[inner.outer_fold==f];outertest=fs[fs.fold==f]
            check(f'joint_{validation}_{f}_inner_excludes_outer_test',set(innerids.expID).isdisjoint(outertest.expID))
            check(f'joint_{validation}_{f}_inner_pair_integrity',innerids.groupby('expID').inner_fold.nunique().eq(1).all())
        for model,sub in oo.groupby('model'):
            check(f'joint_{validation}_{model}_coverage',len(sub)==278 and sub.csv_line.nunique()==278)
            x=sub[probs].to_numpy();y=sub.state.to_numpy(int)
            nll=-np.log(x[np.arange(len(x)),y]);bs=((x-np.eye(8)[y])**2).sum(axis=1)
            check(f'joint_{validation}_{model}_row_scores',np.allclose(nll,sub.nll) and np.allclose(bs,sub.brier8))
            for population,mask in [('all',np.ones(len(sub),bool)),('natural',sub.Type.eq('call')),('control',sub.Type.eq('control'))]:
                r=scores[(scores.validation==validation)&(scores.model==model)&(scores.population==population)].iloc[0]
                check(f'joint_{validation}_{model}_{population}_scores',np.isclose(nll[mask].mean(),r.nll) and np.isclose(bs[mask].mean(),r.brier8))
        tuning=pd.read_csv(folder/f'{validation}_tuning.csv')
        for f in range(5):
            winner=tuning[tuning.outer_fold==f].sort_values(['nll','model','lambda']).iloc[0]
            a=oo[(oo.fold==f)&(oo.model=='selected_inner')].sort_values('csv_line')
            b=oo[(oo.fold==f)&(oo.model==winner.model)].sort_values('csv_line')
            check(f'joint_{validation}_{f}_inner_selection',np.allclose(a[probs],b[probs]))
    from .supplement_joint import InteractionJoint
    c=json.loads((OUT/'joint/selected_model.json').read_text(encoding='utf-8'))
    jm=InteractionJoint(c['model'],c['lambda']);jm.theta=np.array(c['theta']);jm.k=len(c['features']);jm.q=len(c['interaction_terms'])
    q4=pd.read_csv(OUT/'joint/q4_conditional_probabilities.csv')
    check('joint_selected_coefficients_reproduce_q4',np.allclose(jm.predict(q4),q4[probs]))
    check('joint_q4_and_representative_complete',len(q4)==480 and len(pd.read_csv(OUT/'joint/joint_representative.csv'))==36)
    # Original baselines are genuinely fold-local; verify them directly from source rows.
    from .supplement_intensity import prepare as intensity_data
    di=intensity_data();io=pd.read_csv(OUT/'intensity/oof_predictions.csv');isc=pd.read_csv(OUT/'intensity/scores.csv')
    for (field,model),sub in io.groupby(['field','model']):
        check(f'intensity_{field}_{model}_coverage',len(sub)==278 and sub.csv_line.nunique()==278)
        check(f'intensity_{field}_{model}_shared_folds',sub.set_index('csv_line').fold.sort_index().equals(shared.set_index('csv_line').fold.sort_index()))
        truth=di.set_index('csv_line')[field]
        check(f'intensity_{field}_{model}_target',np.allclose(sub.observed,sub.csv_line.map(truth)))
        for pop,col in [('all','mean_all'),('positive','mean_positive')]:
            ss=sub if pop=='all' else sub[sub.observed>0];err=ss[col]-ss.observed
            r=isc[(isc.field==field)&(isc.model==model)&(isc.population==pop)].iloc[0]
            check(f'intensity_{field}_{model}_{pop}_score',np.isclose(np.sqrt(np.mean(err**2)),r.rmse) and np.isclose(np.mean(abs(err)),r.mae))
        if model in ['train_mean','stimulus_mean']:
            for f,(tr,te) in enumerate(splits(di)):
                train=di.iloc[tr];test=sub[sub.fold==f]
                expected=np.repeat(train[field].mean(),len(test)) if model=='train_mean' else test.CallType.map(train.groupby('CallType')[field].mean()).to_numpy()
                check(f'intensity_{field}_{model}_{f}_train_only_baseline',np.allclose(test.mean_all,expected))
    # Independently derive per-second event outcomes and losses from saved OOF curves.
    from .time_intensity import endpoint
    z=np.load(OUT/'time/oof_curves.npz');oo=pd.read_csv(OUT/'time/oof_predictions.csv');eps=['heads','vocal','approach','any'];grid=np.arange(61)
    check('time_oof_row_order',np.array_equal(z['csv_line'],d.csv_line) and np.array_equal(z['expID'],d.expID))
    for model in [k for k in z.files if k not in ['csv_line','expID']]:
        curves=z[model];check(f'time_{model}_cdf',np.isfinite(curves).all() and (curves>=0).all() and (curves<=1).all() and (np.diff(curves,axis=2)>=-1e-10).all())
        for j,ep in enumerate(eps):
            e,t=endpoint(d,ep);pred=curves[j];truth=(t[:,None]<=grid)&e[:,None].astype(bool);errors=(pred-truth)**2
            sub=oo[(oo.model==model)&(oo.endpoint==ep)].set_index('csv_line').loc[d.csv_line]
            rr=np.ceil(t).astype(int);ii=np.arange(len(d));prev=np.where(rr>0,pred[ii,np.maximum(rr-1,0)],0)
            mass=np.where(e,pred[ii,rr]-prev,1-pred[:,-1])
            for metric,expected in [('brier4',errors[:,[3,10,30,60]].mean(axis=1)),('ibs',errors.mean(axis=1)),('brier60',errors[:,-1]),('brier0',errors[:,0]),('nll',-np.log(np.maximum(mass,1e-15)))]:
                check(f'time_{model}_{ep}_{metric}',np.allclose(expected,sub[metric]))
        lower=curves[:3].max(axis=0);upper=np.minimum(1,curves[:3].sum(axis=0));p=np.clip(curves[3],lower,upper)
        sub=oo[(oo.model==model+'_union_projected')&(oo.endpoint=='any')].set_index('csv_line').loc[d.csv_line]
        check(f'time_{model}_projected60',np.allclose(p[:,-1],sub.p60))
    rep=pd.read_csv(OUT/'time/representative.csv');check('time_two_part_representative_complete',len(rep[rep.model=='two_part'])==144)
    tp=rep[rep.model=='two_part'];check('two_part_p60_matches_joint',np.allclose(tp.p60,tp.joint_p60))
    original=pd.read_csv(REPO/'results/q3/joint_representative.csv');m=tp.merge(original,on=['Context','CallType','Distance','Npenguins','VocalNcallsBefore'])
    check('two_part_p60_matches_original_q4',np.allclose(m.p60,m.apply(lambda r:r['p_'+r.endpoint],axis=1)))
    bs=np.load(OUT/'time/bootstrap_summary.npz')
    for model in ['two_part','discrete_selected','selected']:
        for j,ep in enumerate(eps):
            rr=rep[(rep.model==model)&(rep.endpoint==ep)]
            for k,field in enumerate(['p60','rmst60']):
                lo,hi=np.quantile(bs[model][:,j,k,:],[.025,.975],axis=0)
                check(f'time_{model}_{ep}_{field}_bootstrap_ci',np.allclose(lo,rr[field+'_low']) and np.allclose(hi,rr[field+'_high']))
    from .supplement_intensity import validate_outputs
    intensity_validation=validate_outputs(OUT/'intensity')
    check('intensity_specialized_validation',intensity_validation.get('passed',True) if isinstance(intensity_validation,dict) else True)
    report={'passed':all(c['passed'] for c in checks),'n_checks':len(checks),'n_failed':sum(not c['passed'] for c in checks),'checks':checks}
    (OUT/'validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    if not report['passed']:raise AssertionError([c for c in checks if not c['passed']])
    print(json.dumps({k:report[k] for k in ['passed','n_checks','n_failed']}),flush=True)
    return report

if __name__=='__main__':run()
