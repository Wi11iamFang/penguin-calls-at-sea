"""Fused Q2 pipeline: sigmoid mean, M4 bottleneck, explicit observation diagnostics."""
import argparse
from pathlib import Path
import json
import platform
import importlib.metadata
import numpy as np
import pandas as pd
from .__main__ import DIST,CALLS,METRICS,THRESHOLDS,load_data,sha,save_csv
from .models import continuous_range
from .fusion_models import FUSION_METHODS,ROLE_MODELS,fit_fusion,serialize


def raw_array(directory):
    raw=np.empty((3,3,300,7))
    for j,metric in enumerate(METRICS):
        for k,call in enumerate(CALLS):
            name=f'Data{3+3*j+k:02d}_correlation1m_{call}_call_{metric}.csv'
            raw[k,j]=pd.read_csv(directory/name).to_numpy(float)
    return raw


def target_cube(summary,target='mean',distances=DIST):
    return np.array([[summary[(summary.call==c)&(summary.metric==m)].set_index('distance_m')
                    .loc[distances,target].to_numpy() for m in METRICS] for c in CALLS])


def fit_cube(model,x,values,edf=3.):
    curves={}; diagnostics=[]
    for k,c in enumerate(CALLS):
        for j,m in enumerate(METRICS):
            try:
                curve=fit_fusion(model,x,values[k,j],edf)
                grid=np.unique(np.r_[np.linspace(x[0],x[-1],4097),x])
                y=curve(grid)
                if not np.isfinite(y).all():raise RuntimeError('Nonfinite training-window predictions')
                curves[c,m]=curve
                error=curve(x)-values[k,j]
                diagnostics.append(dict(model_id=model,call=c,metric=m,status='ok',error='',
                    min_prediction=y.min(),max_prediction=y.max(),outside_legal=bool(np.any(abs(y)>1+1e-8)),
                    increasing_segments=int((np.diff(y)>1e-9).sum()),
                    residual_bias=error.mean(),max_abs_residual=abs(error).max()))
            except (ValueError,RuntimeError,np.linalg.LinAlgError) as exc:
                curves[c,m]=None
                diagnostics.append(dict(model_id=model,call=c,metric=m,status='failed',error=str(exc)))
    return curves,diagnostics


def predict_cube(curves,d):
    d=np.atleast_1d(d)
    return np.array([[curves[c,m](d) if curves[c,m] is not None else np.full(len(d),np.nan)
                      for m in METRICS] for c in CALLS])


def validation(summary,models=None,target='mean',edf=3.):
    values=target_cube(summary,target); records=[]
    for model in models or FUSION_METHODS:
        for d in DIST:
            keep=DIST!=d; ix=np.flatnonzero(~keep)[0]
            curves,diag=fit_cube(model,DIST[keep],values[:,:,keep],edf)
            pred=predict_cube(curves,[d])[:,:,0]
            for k,call in enumerate(CALLS):
                for rule,truth,p in [('components',values[k,:,ix],pred[k]),
                         ('mean',[values[k,:,ix].mean()],[pred[k].mean()]),
                         ('all',[values[k,:,ix].min()],[pred[k].min()])]:
                    for j,(o,v) in enumerate(zip(truth,p)):
                        failed=curves[call,METRICS[j]] is None if rule=='components' else any(curves[call,m] is None for m in METRICS)
                        status='failed' if failed else ('ok' if np.isfinite(v) else 'unsupported')
                        records.append(dict(model_id=model,rule=rule,call=call,
                            metric=METRICS[j] if rule=='components' else rule,distance_m=d,
                            split='interior' if 4<d<256 else 'boundary',
                            train_distances=','.join(str(int(v)) for v in DIST[keep]),
                            observed=o,prediction=v,error=v-o,status=status,target=target,nominal_edf=edf))
    return pd.DataFrame(records)


def validation_scores(frame,keys):
    rows=[]
    for group,g in frame.groupby(keys,sort=True):
        group=group if isinstance(group,tuple) else (group,)
        finite=np.isfinite(g.prediction); err=g.loc[finite,'error']
        # Partial successes must never obtain a favourable ranked score.
        complete=bool(finite.all())
        rows.append(dict(zip(keys,group),n_expected=len(g),n_scored=int(finite.sum()),
            mae=abs(err).mean() if complete else np.nan,rmse=np.sqrt((err**2).mean()) if complete else np.nan,
            bias=err.mean() if complete else np.nan,failures=int((g.status=='failed').sum()),
            unsupported=int((g.status=='unsupported').sum()),outside_legal=int((abs(g.loc[finite,'prediction'])>1).sum())))
    return pd.DataFrame(rows)


def scenario_ranges(curves,model,scenario,lo=4.,hi=256.,weights=False):
    grid=np.unique(np.r_[np.linspace(lo,hi,4097),
        *[v.x for v in curves.values() if v is not None]])
    values=predict_cube(curves,grid)
    rules=[('mean',np.ones(3)/3,'equal')]
    if weights:
        rules += [('mean',np.array([i,j,4-i-j])/4,f'w_{i}_{j}_{4-i-j}')
                  for i in range(5) for j in range(5-i)]
    records=[]
    for k,call in enumerate(CALLS):
        to_evaluate=[(r,(values[k]*w[:,None]).sum(axis=0),tag) for r,w,tag in rules]
        to_evaluate += [('all',values[k].min(axis=0),'equal')]
        if scenario=='baseline':to_evaluate += [(m,values[k,j],'equal') for j,m in enumerate(METRICS)]
        for rule,y,weight in to_evaluate:
            for threshold in THRESHOLDS:
                records.append(dict(model_id=model,scenario=scenario,call=call,rule=rule,
                    weight=weight,threshold=threshold,support_min_m=lo,support_max_m=hi,
                    **continuous_range(grid,y,threshold)))
    return records


def threshold_stability(ranges):
    scenarios=['baseline','median',*[f'drop_{int(d)}m' for d in DIST[1:-1]]]
    a=ranges[(ranges.weight=='equal')&ranges.rule.isin(['mean','all'])&ranges.scenario.isin(scenarios)]
    rows=[]
    for key,g in a.groupby(['model_id','call','rule','threshold']):
        if len(g)!=7:continue
        base=g[g.scenario=='baseline'].iloc[0]; crossings=g[g.status=='crossing']
        rows.append(dict(zip(['model_id','call','rule','threshold'],key),scenarios=7,
            crossings=len(crossings),below_near=int((g.status=='below_near').sum()),
            right_censored=int((g.status=='right_censored').sum()),unsupported=int((g.status=='unsupported').sum()),
            baseline_radius_m=base.radius_m,baseline_status=base.status,
            min_crossing_m=crossings.radius_m.min(),max_crossing_m=crossings.radius_m.max(),
            crossing_span_m=crossings.radius_m.max()-crossings.radius_m.min()))
    return pd.DataFrame(rows)


def playback_checks(path,fits):
    data=pd.read_csv(path); rows=[]
    for model in ['M7','M4','IR_LOG']:
        for k,call in enumerate(CALLS):
            label={'flat':'flat','modulated':'mod','twovoice':'tv'}[call]
            subset=data[(data.Type=='call')&(data.CallType==label)]
            inside=subset[subset.Distance.between(4,256)]
            parts=predict_cube(fits[model],inside.Distance.to_numpy())[k]
            for rule,values in [('mean',parts.mean(axis=0)),('all',parts.min(axis=0))]:
                grid=np.linspace(4,256,4097); y=predict_cube(fits[model],grid)[k]
                r=continuous_range(grid,y.mean(axis=0) if rule=='mean' else y.min(axis=0),.5)
                beyond=inside.Distance>r['radius_m'] if r['status']=='crossing' else np.zeros(len(inside),bool)
                rows.append(dict(model_id=model,rule=rule,call=call,n_total=len(subset),n_in_support=len(inside),
                    n_pass=int((values>=.5).sum()),n_fail=int((values<.5).sum()),
                    n_beyond_range=int(np.sum(beyond)),responses_beyond_range=int(inside.loc[beyond,'ResponseYesNo'].sum()),
                    response_definition='original ResponseYesNo',threshold=.5,
                    max_playback_distance_m=float(subset.Distance.max()),radius_m=r['radius_m'],status=r['status']))
    return pd.DataFrame(rows)


def run(data_dir,out):
    from .uncertainty import (summary_cells, completion_bounds, missing_sensitivity,
                              row_order_diagnostic, raw_rebound_diagnostics)
    out.mkdir(parents=True,exist_ok=True)
    summary,inputs=load_data(data_dir); raw=raw_array(data_dir)
    from .retention import retention_summary
    save_csv(out,'comparison_retention.csv',retention_summary(raw))
    pb=data_dir/'Data02_AfricanPenguins_playbacks_data.csv'
    expected=json.loads(Path(__file__).with_name('expected_inputs.json').read_text())
    if not pb.is_file() or expected.get(pb.name)!=sha(pb):
        raise ValueError('Data02 missing or does not match the Q2 input hash lock')
    stable=summary_cells(raw)
    # Canonical summation removes floating-point row-order effects, too.
    for k,call in enumerate(CALLS):
        for j,metric in enumerate(METRICS):
            for h,d in enumerate(DIST):
                idx=(summary.call==call)&(summary.metric==metric)&(summary.distance_m==d)
                mean=stable['mean'][k,j,h]; n=stable['n_valid'][k,j,h]; missing=300-n
                summary.loc[idx,'mean']=mean
                summary.loc[idx,'missing_low']=stable['completion_low'][k,j,h]
                summary.loc[idx,'missing_high']=stable['completion_high'][k,j,h]
                summary.loc[idx,'missing_zero']=mean*n/300
                summary.loc[idx,'missing_shift']=(mean*n+missing*np.clip(mean-.1,-1,1))/300
    save_csv(out,'distance_summary.csv',summary)
    held=validation(summary); save_csv(out,'validation_predictions.csv',held)
    interior=held[held.split=='interior']
    sc=validation_scores(interior,['model_id','rule'])
    sc['rank']=sc.groupby('rule').mae.rank(method='min',na_option='bottom').astype(int)
    save_csv(out,'validation_scores.csv',sc)
    wide=sc.pivot(index='model_id',columns='rule',values=['mae','rmse','n_scored','failures','outside_legal'])
    wide.columns=['_'.join(c) for c in wide.columns];wide=wide.reset_index()
    wide['implementation']=wide.model_id.map(FUSION_METHODS)
    save_csv(out,'unified_validation.csv',wide)
    for group in ['call','metric','distance_m']:
        save_csv(out,f'validation_by_{group}.csv',validation_scores(interior,['model_id','rule',group]))
    save_csv(out,'boundary_diagnostics.csv',validation_scores(held[held.split=='boundary'],['model_id','rule','distance_m']))
    near=[]
    for t in [.5,.6,.7]:
        subset=interior[(interior.rule!='components')&(abs(interior.observed-t)<=.1)]
        for key,g in subset.groupby(['model_id','rule']):
            near.append(dict(model_id=key[0],rule=key[1],threshold=t,n_near=len(g),
                near_mae=abs(g.error).mean(),near_bias=g.error.mean(),
                crossing_side_errors=int(((g.prediction>=t)!=(g.observed>=t)).sum()),
                selection_policy='diagnostic only, observed threshold +/-0.1'))
    save_csv(out,'threshold_local_diagnostic.csv',near)
    settings=[]
    for name,target,models,edf in [('median','median',['M7','M4'],3.),
        ('edf2.5','mean',['M4'],2.5),('edf3.5','mean',['M4'],3.5)]:
        h=validation(summary,models,target,edf)
        save_csv(out,f'validation_{name}_predictions.csv',h)
        v=validation_scores(h[h.split=='interior'],['model_id','rule']);v['setting']=name;settings.append(v)
    save_csv(out,'setting_validation_scores.csv',pd.concat(settings,ignore_index=True))
    range_rows=[]; fit_diag=[]; parameters=[]; dense=[]; fits={}; residuals=[]
    for model in FUSION_METHODS:
        scenarios=[('baseline','mean',None,3.)]
        if model in ['M7','M4']:
            scenarios += [('median','median',None,3.)]
            scenarios += [(f'drop_{int(d)}m','mean',d,3.) for d in DIST]
            scenarios += [(s,s,None,3.) for s in ['missing_zero','missing_shift','missing_low','missing_high']]
            if model=='M4':scenarios += [('edf2.5','mean',None,2.5),('edf3.5','mean',None,3.5)]
        for scenario,target,drop,edf in scenarios:
            x=DIST if drop is None else DIST[DIST!=drop]
            values=target_cube(summary,target,x); curves,diag=fit_cube(model,x,values,edf)
            for v in diag:v['scenario']=scenario
            fit_diag+=diag
            range_rows += scenario_ranges(curves,model,scenario,x[0],x[-1],
                                weights=scenario=='baseline' and model in ['M7','M4'])
            if scenario=='baseline':
                fits[model]=curves
                for (call,metric),curve in curves.items():
                    if curve is not None:parameters.append(dict(call=call,metric=metric,**serialize(curve,model)))
                grid=np.unique(np.r_[np.linspace(4,256,1009),DIST])
                parts=predict_cube(curves,grid)
                for k,call in enumerate(CALLS):
                    for h,d in enumerate(grid):
                        dense.append(dict(model_id=model,call=call,distance_m=d,
                            **{m:parts[k,j,h] for j,m in enumerate(METRICS)},
                            equal_mean=parts[k,:,h].mean(),all_min=parts[k,:,h].min()))
                nodeparts=predict_cube(curves,DIST)
                for k,call in enumerate(CALLS):
                    for j,metric in enumerate(METRICS):
                        for h,d in enumerate(DIST):residuals.append(dict(model_id=model,call=call,metric=metric,
                            distance_m=d,observed=values[k,j,h],prediction=nodeparts[k,j,h],
                            residual=nodeparts[k,j,h]-values[k,j,h]))
        print(f'{model}: validation and full fits complete',flush=True)
    ranges=save_csv(out,'threshold_ranges.csv',range_rows)
    diag=save_csv(out,'fit_diagnostics.csv',fit_diag)
    save_csv(out,'training_residuals.csv',residuals)
    curves_df=save_csv(out,'fitted_curves.csv',dense)
    save_csv(out,'threshold_stability.csv',threshold_stability(ranges))
    base=ranges[(ranges.scenario=='baseline')&(ranges.weight=='equal')]
    save_csv(out,'example_ranges.csv',base[base.threshold.isin([.5,.6,.7])])
    selected=base[((base.rule=='mean')&(base.model_id=='M7'))|((base.rule=='all')&(base.model_id=='M4'))].copy()
    selected['role']=np.where(selected.rule=='mean','mean_prediction','bottleneck_analysis')
    save_csv(out,'recommended_threshold_grid.csv',selected)
    selected_curves=pd.concat([curves_df[curves_df.model_id==m].assign(role=role,rule=r)
        for r,m,role in [('mean','M7','mean_prediction'),('all','M4','bottleneck_analysis')]],ignore_index=True)
    selected_curves['selected_fidelity']=np.where(selected_curves.rule=='mean',selected_curves.equal_mean,selected_curves.all_min)
    save_csv(out,'recommended_curves.csv',selected_curves)
    orders=[]
    for key,g in ranges[ranges.rule.isin(['mean','all'])].groupby(['model_id','scenario','rule','weight','threshold']):
        g=g.assign(sort_value=g.radius_m.fillna(-np.inf)).sort_values(['sort_value','call'],ascending=[False,True])
        orders.append(dict(zip(['model_id','scenario','rule','weight','threshold'],key),
            descending_order='>'.join(g.call),statuses='|'.join(g.status),
            strict_identified=bool((g.status=='crossing').all() and np.all(abs(np.diff(g.radius_m))>1e-6))))
    save_csv(out,'call_order_sensitivity.csv',orders)
    legal_bounds = completion_bounds(raw)
    save_csv(out,'completion_bounds.csv',legal_bounds)
    for name, table in missing_sensitivity(raw,legal_bounds).items():
        save_csv(out,name+'.csv',table)
    save_csv(out,'row_order_diagnostic.csv',row_order_diagnostic(raw))
    for name,df in raw_rebound_diagnostics(raw).items():save_csv(out,name+'.csv',df)
    save_csv(out,'playback_checks.csv',playback_checks(pb,fits))
    (out/'fitted_parameters.json').write_text(json.dumps(parameters,indent=2),encoding='utf-8')
    selection=dict(version='fusion-v2',mean_model='M7',bottleneck_model='M4',
        selection_basis='User-approved task-specific roles after internal comparison; not external validation',
        same_model_aggregation_controls=True,uncertainty_types=['setting_sensitivity','PAVA_missing_completion_outer_bounds','new_source_sampling_not_identified'],
        completion_bound_scope='IR_LOG only; does not bound M7, M4 or biological recognition',
        support_m=[4,256],no_significance_claim=True,calibrated_recognition_probability=False)
    (out/'selection.json').write_text(json.dumps(selection,indent=2),encoding='utf-8')
    manifest=dict(version='fusion-v2',python=platform.python_version(),
        packages={p:importlib.metadata.version(p) for p in ['numpy','pandas','scipy','scikit-learn','matplotlib']},
        inputs=[*inputs,dict(file=pb.name,sha256=sha(pb))],
        sources={p.name:sha(p) for p in sorted(Path(__file__).parent.glob('*.py'))},
        main_folds=DIST[1:-1].tolist(),boundary_folds=[4,256],main_expected_counts=dict(components=45,mean=15,all=15),
        roles=ROLE_MODELS,row_order_diagnostic_seed=20261126,threshold_grid=THRESHOLDS.tolist(),
        peer_reference='zeta-fivecheck-git bcf258a9a275dcfa20fe09f28d15f8ea1c6b1697; reviewed Q2 formulas, no runtime dependency',
        protocol_sha256=sha(Path(__file__).with_name('PROTOCOL.md')))
    (out/'run_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    if (diag[diag.model_id.isin(['M7','M4'])].status!='ok').any():raise RuntimeError('Selected-model fitting failure; inspect fit_diagnostics')
    print(sc[sc.model_id.isin(['M7','M4'])].to_string(index=False),flush=True)


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--data-dir',type=Path,required=True)
    parser.add_argument('--out',type=Path,default=Path('results/q2/fusion'))
    args=parser.parse_args();run(args.data_dir,args.out)


if __name__=='__main__':main()
