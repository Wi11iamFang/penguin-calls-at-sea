"""Q3 censored first-event timing and separate response intensity.

Run: python -m q3.time_intensity --bootstrap 200
Only the named original Data02 is read. No imputation of event onset from counts.
"""
from __future__ import annotations
import argparse
import json
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, gammaln
from scipy.stats import spearmanr
from sklearn.model_selection import KFold
from statsmodels.duration.hazard_regression import PHReg
from .audit import paths

SEED = 20261126
CONTEXTS = ['commuting', 'searching', 'after']
CALLS = ['control', 'flat', 'mod', 'tv']
ENDPOINTS = ['heads', 'vocal', 'approach', 'any']
FEATURES = ['context_searching', 'context_after', 'call_flat', 'call_mod', 'call_tv',
            'distance_per_100m', 'log_npenguins_over_8', 'log1p_pre_calls']
BINS = [(0, 0), (1, 2), (3, 5), (6, 10), (11, 20), (21, 40), (41, 60)]


def load(root):
    path, _ = paths(root)
    d = pd.read_csv(path)
    d['csv_line'] = np.arange(len(d)) + 2
    assert len(d) == 278 and d.expID.nunique() == 139
    return d


def features(d):
    return np.column_stack([(d.Context == 'searching'), (d.Context == 'after'),
        (d.CallType == 'flat'), (d.CallType == 'mod'), (d.CallType == 'tv'),
        d.Distance.to_numpy(float)/100, np.log(d.Npenguins.to_numpy(float)/8),
        np.log1p(d.VocalNcallsBefore.to_numpy(float))]).astype(float)


def endpoint(d, name, trust_time=False):
    flags = np.column_stack([d.HeadsUpYesNo.eq(1), d.VocalNcalls.gt(0),
        d.ApproachLatency.notna() if trust_time else d.ApproachYesNo.eq(1)])
    times = d[['HeadsUpLatency', 'VocalLatency', 'ApproachLatency']].to_numpy(float)
    assert np.isfinite(times[flags]).all()
    assert ((times[flags] >= 0) & (times[flags] <= 60)).all()
    valid = np.where(flags, times, np.inf)
    if name == 'any':
        event = flags.any(axis=1)
        time = np.min(valid, axis=1)
    else:
        j = ENDPOINTS.index(name)
        event, time = flags[:, j], valid[:, j]
    return event.astype(int), np.where(event, time, 60.)


def representative():
    return pd.DataFrame([dict(Context=c, CallType=a, Distance=z, Npenguins=8,
        VocalNcallsBefore=0) for c in CONTEXTS for a in CALLS for z in [50,100,150]])


def splits(d, k=5, seed=SEED):
    ids = np.array(sorted(d.expID.unique()))
    for tr, te in KFold(k, shuffle=True, random_state=seed).split(ids):
        train = np.flatnonzero(d.expID.isin(ids[tr]))
        test = np.flatnonzero(d.expID.isin(ids[te]))
        assert set(d.iloc[train].expID).isdisjoint(d.iloc[test].expID)
        yield train, test


def design(d, event, time, has_zero, nonph):
    """Aggregate identical person-second Bernoulli likelihood terms by interval."""
    x = features(d)
    bins = BINS if has_zero else BINS[1:]
    t = np.ceil(time).astype(int)
    mats, exposure, deaths, owners = [], [], [], []
    for j, (lo, hi) in enumerate(bins):
        m = np.clip(t-lo+1, 0, hi-lo+1).astype(float)
        # A zero-second event removes the individual from all positive-time risk sets.
        m = np.where(event & (t < lo), 0, m)
        y = ((event == 1) & (t >= lo) & (t <= hi)).astype(float)
        z = np.column_stack([np.tile(np.eye(len(bins))[j], (len(d),1)), x])
        if nonph:
            z = np.column_stack([z, x[:,2:5] * float(hi <= 5)])
        keep = m > 0
        mats.append(z[keep]); exposure.append(m[keep]); deaths.append(y[keep])
        owners.append(np.flatnonzero(keep))
    return np.vstack(mats), np.concatenate(exposure), np.concatenate(deaths), np.concatenate(owners)


def fit_time(d, event, time, has_zero, nonph=False, ridge=1.):
    z, m, y, owner = design(d,event,time,has_zero,nonph)
    k = 7 if has_zero else 6
    penalty = np.r_[np.repeat(.01,k), np.repeat(ridge,z.shape[1]-k)]
    start = np.r_[np.repeat(-5.,k), np.zeros(z.shape[1]-k)]
    def obj(b):
        eta = z@b
        val = (m*np.logaddexp(0,eta)-y*eta).sum() + .5*(penalty*b*b).sum()
        grad = z.T@(m*expit(eta)-y)+penalty*b
        return val, grad
    opt = minimize(obj, start, jac=True, method='L-BFGS-B', options={'maxiter':400,'ftol':1e-10,'gtol':1e-6})
    if not opt.success:
        raise RuntimeError('Timing optimization failed: '+str(opt.message))
    return dict(beta=opt.x, zero=has_zero, nonph=nonph, ridge=ridge,
                gradient_max=float(np.abs(opt.jac).max()), iterations=int(opt.nit))


def time_curves(model, d):
    x = features(d)
    bins = BINS if model['zero'] else BINS[1:]
    hazard = np.zeros((len(d),61))
    for j,(lo,hi) in enumerate(bins):
        z = np.column_stack([np.tile(np.eye(len(bins))[j],(len(d),1)),x])
        if model['nonph']:
            z = np.column_stack([z,x[:,2:5]*float(hi<=5)])
        hazard[:,lo:hi+1] = expit(z@model['beta'])[:,None]
    surv = np.cumprod(1-hazard,axis=1)
    p = 1-surv[:,-1]
    rmst = surv[:,:60].sum(axis=1)
    reached = (surv<=.5).any(axis=1)
    median = np.where(reached,(surv<=.5).argmax(axis=1),np.nan)
    return hazard,surv,p,rmst,median


def loss_time(model,d,event,time):
    z,m,y,owner = design(d,event,time,model['zero'],model['nonph'])
    eta=z@model['beta']
    nll=np.bincount(owner,weights=m*np.logaddexp(0,eta)-y*eta,minlength=len(d))
    _,s,p,_,_=time_curves(model,d)
    observed_survival=(time[:,None]>np.arange(61)[None,:]) | (event[:,None]==0)
    # Administrative censoring at exactly 60 s: survival labels through 60 are observed.
    ibs=np.mean((s-observed_survival)**2,axis=1)
    return nll,ibs,p


def tune(d,e,t,zero,nonph):
    scores=[]
    for ridge in [.1,1.,10.]:
        values=[]
        for tr,te in splits(d,3,SEED+17):
            model=fit_time(d.iloc[tr],e[tr],t[tr],zero,nonph,ridge)
            values.extend(loss_time(model,d.iloc[te],e[te],t[te])[0])
        scores.append((float(np.mean(values)),ridge))
    return min(scores)[1],scores


def km(d,ep,trust_time=False):
    e,t=endpoint(d,ep,trust_time)
    # With one common administrative horizon and no earlier censoring, KM = 1-empirical CDF.
    times=np.unique(np.r_[0,t[e==1],60])
    rows=[dict(time=float(u),n=len(d),at_risk=int(np.sum(t>=u)),events=int(np.sum((t==u)&(e==1))),
               survival=float(1-np.mean((t<=u)&(e==1)))) for u in times]
    p=float(e.mean()); rmst=float(np.mean(np.where(e,t,60)))
    med=float(np.sort(t[e==1])[int(np.ceil(len(d)/2))-1]) if e.sum()>=np.ceil(len(d)/2) else np.nan
    return rows,dict(n=len(d),events=int(e.sum()),p60=p,rmst60=rmst,median=med,
                     event_conditional_median=float(np.median(t[e==1])) if e.sum() else np.nan)


def cox_diagnostic(d,ep):
    e,t=endpoint(d,ep)
    x=features(d)
    result={'endpoint':ep,'events':int(e.sum()),'zero_events':int(np.sum((e==1)&(t==0))),
            'unique_event_times':int(len(np.unique(t[e==1]))),'tied_event_fraction':float(1-len(np.unique(t[e==1]))/max(1,e.sum()))}
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter('always')
        try:
            fit=PHReg(t,x,status=e,ties='efron').fit(groups=d.expID.to_numpy(),disp=False,maxiter=200)
            result['fit_finite']=bool(np.isfinite(fit.params).all() and np.isfinite(fit.bse).all())
            result['max_abs_beta']=float(np.max(np.abs(fit.params)))
            result['coefficients']=dict(zip(FEATURES,fit.params.tolist()))
            result['cluster_expID_standard_errors']=dict(zip(FEATURES,fit.bse.tolist()))
            correlations=[]
            r=fit.schoenfeld_residuals
            for j,name in enumerate(FEATURES):
                keep=(e==1)&np.isfinite(r[:,j])
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    stat,p=spearmanr(np.log1p(t[keep]),r[keep,j])
                correlations.append(dict(feature=name,spearman_r=float(stat),p_descriptive_only=float(p)))
            result['residual_time_screen']=correlations
        except Exception as exc:
            result['fit_finite']=False;result['error']=repr(exc)
        result['warnings']=[str(w.message) for w in ws]
    result['use']='Starting diagnostic only; residual screen is not a cluster-valid PH test.'
    return result


def support_rows(d,g,e,t):
    rows=[]
    for _,r in g.iterrows():
        same=(d.Context==r.Context)&(d.CallType==r.CallType)
        exact=same&(d.Distance==r.Distance)
        full=exact&(d.Npenguins==8)&(d.VocalNcallsBefore==0)
        sub=d[same]
        outside=not len(sub) or r.Distance<sub.Distance.min() or r.Distance>sub.Distance.max()
        group_outside=not len(sub) or r.Npenguins<sub.Npenguins.min() or r.Npenguins>sub.Npenguins.max()
        rows.append(dict(observed_context_call_n=int(same.sum()),observed_context_call_events=int(e[same].sum()),
            observed_at_distance_n=int(exact.sum()),observed_at_distance_events=int(e[exact].sum()),
            observed_at_distance_rate=float(e[exact].mean()) if exact.sum() else np.nan,
            observed_at_distance_rmst60=float(np.mean(np.where(e[exact],t[exact],60))) if exact.sum() else np.nan,
            exact_N8_baseline0_n=int(full.sum()),exact_N8_baseline0_events=int(e[full].sum()),
            support_distance_min=float(sub.Distance.min()) if len(sub) else np.nan,
            support_distance_max=float(sub.Distance.max()) if len(sub) else np.nan,
            support_npenguins_min=float(sub.Npenguins.min()) if len(sub) else np.nan,
            support_npenguins_max=float(sub.Npenguins.max()) if len(sub) else np.nan,
            group_extrapolation=bool(group_outside),any_extrapolation=bool(outside or group_outside),
            distance_extrapolation=bool(outside),zero_observed_at_distance=bool(exact.sum()>0 and e[exact].sum()==0),
            support_status=('distance_extrapolation' if outside else ('no_exact_distance_sample' if not exact.sum() else ('observed_zero' if not e[exact].sum() else 'observed_positive')))))
    return pd.DataFrame(rows)


def truncated_logpmf(y,mu,size=None):
    if size is None:
        return y*np.log(mu)-mu-gammaln(y+1)-np.log(-np.expm1(-mu))
    logp0=size*(np.log(size)-np.log(size+mu))
    return gammaln(y+size)-gammaln(size)-gammaln(y+1)+logp0+y*(np.log(mu)-np.log(size+mu))-np.log(-np.expm1(logp0))


def fit_count(d,family):
    x=np.column_stack([np.ones(len(d)),features(d)]); y=d.VocalNcalls.to_numpy(float)
    assert (y>0).all()
    p=x.shape[1]
    start=np.r_[np.log(max(.1,y.mean())),np.zeros(p-1)]
    if family=='ztnb':start=np.r_[start,1.]
    def objective(b):
        mu=np.exp(np.clip(x@b[:p],-15,15)); size=np.exp(b[-1]) if family=='ztnb' else None
        return -truncated_logpmf(y,mu,size).sum()+.5*np.sum(b[1:p]**2)+(.005*b[-1]**2 if family=='ztnb' else 0)
    opt=minimize(objective,start,method='L-BFGS-B',bounds=[(-10,10)]*p+([(-5,8)] if family=='ztnb' else []),options={'maxiter':500,'ftol':1e-10})
    if not opt.success:raise RuntimeError('count fit: '+str(opt.message))
    return dict(beta=opt.x[:p],size=float(np.exp(opt.x[-1])) if family=='ztnb' else None,family=family)


def predict_count(model,d):
    x=np.column_stack([np.ones(len(d)),features(d)])
    mu=np.exp(np.clip(x@model['beta'],-15,15)); size=model['size']
    p0=np.exp(-mu) if size is None else (size/(size+mu))**size
    return mu/(1-p0),mu


def fit_duration(d,values):
    x=np.column_stack([np.ones(len(d)),features(d)]);y=np.asarray(values)/60
    pen=np.r_[.01,np.ones(x.shape[1]-1)]
    def obj(b):
        eta=x@b
        return np.sum(np.logaddexp(0,eta)-y*eta)+.5*np.sum(pen*b*b),x.T@(expit(eta)-y)+pen*b
    opt=minimize(obj,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':400,'ftol':1e-10})
    if not opt.success:raise RuntimeError('duration fit: '+str(opt.message))
    return opt.x


def run(root=None,out=None,bootstrap=200):
    repo=Path(__file__).resolve().parents[1]
    root=Path(root) if root else repo
    out=Path(out) if out else repo/'results/q3'
    out.mkdir(parents=True,exist_ok=True)
    d=load(root);g=representative(); rng=np.random.default_rng(SEED+5)
    ids=np.array(sorted(d.expID.unique()))
    boot_indices=[np.concatenate([np.flatnonzero(d.expID==k) for k in rng.choice(ids,len(ids),replace=True)]) for _ in range(bootstrap)]
    folds=list(splits(d));foldrows=[]
    for f,(tr,te) in enumerate(folds):
        foldrows.extend([dict(fold=f,expID=int(k),role=role) for role,ix in [('train',tr),('test',te)] for k in sorted(d.iloc[ix].expID.unique())])
    pd.DataFrame(foldrows).to_csv(out/'time_folds.csv',index=False)
    diagnostic=[cox_diagnostic(d,ep) for ep in ENDPOINTS]
    def clean_json(x):
        if isinstance(x,dict):return {k:clean_json(v) for k,v in x.items()}
        if isinstance(x,list):return [clean_json(v) for v in x]
        if isinstance(x,float) and not np.isfinite(x):return None
        return x
    (out/'time_cox_diagnostics.json').write_text(json.dumps(clean_json(diagnostic),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    kmrows=[];kmsummary=[];predictions=[];sensitivity=[];cvrows=[];oofrows=[];curverows=[];models={};configs={};calibration=[];bootstrap_survival={};fitted_survival={};selected_oof_survival={}
    for ep in ENDPOINTS:
        print('Time endpoint:',ep,flush=True)
        e,t=endpoint(d,ep);zero=ep in ['heads','any']
        for context,call in [(c,a) for c in CONTEXTS for a in CALLS]+[('all','all')]:
            sub=d if context=='all' else d[(d.Context==context)&(d.CallType==call)]
            rows,summ=km(sub,ep)
            kmrows.extend([dict(endpoint=ep,Context=context,CallType=call,**r) for r in rows])
            kmsummary.append(dict(endpoint=ep,Context=context,CallType=call,**summ))
        oof={False:np.zeros((len(d),3)),True:np.zeros((len(d),3)),'selected':np.zeros((len(d),3))}
        selected_oof_survival[ep]=np.zeros((len(d),61))
        for f,(tr,te) in enumerate(folds):
            candidates=[];fold_survival={}
            for nonph in [False,True]:
                lam,tunes=tune(d.iloc[tr],e[tr],t[tr],zero,nonph)
                model=fit_time(d.iloc[tr],e[tr],t[tr],zero,nonph,lam)
                ll,ibs,p=loss_time(model,d.iloc[te],e[te],t[te])
                oof[nonph][te]=np.column_stack([ll,ibs,p])
                fold_survival[nonph]=time_curves(model,d.iloc[te])[1]
                candidates.append((min(v for v,r in tunes),nonph,lam))
                cvrows.append(dict(endpoint=ep,fold=f,model='time_varying_call' if nonph else 'shared_time_effect',ridge=lam,n_test=len(te),nll=float(ll.mean()),integrated_brier=float(ibs.mean()),brier60=float(np.mean((p-e[te])**2)),inner_scores=json.dumps(tunes)))
            _,selected_structure,selected_ridge=min(candidates)
            oof['selected'][te]=oof[selected_structure][te]
            selected_oof_survival[ep][te]=fold_survival[selected_structure]
            selected_values=oof['selected'][te]
            cvrows.append(dict(endpoint=ep,fold=f,model='selected_inner',selected_structure='time_varying_call' if selected_structure else 'shared_time_effect',ridge=selected_ridge,n_test=len(te),nll=float(selected_values[:,0].mean()),integrated_brier=float(selected_values[:,1].mean()),brier60=float(np.mean((selected_values[:,2]-e[te])**2)),inner_scores=json.dumps(candidates)))
        final_tunes={a:tune(d,e,t,zero,a) for a in [False,True]}
        _,nonph,lam=min((min(v for v,r in scores),a,chosen) for a,(chosen,scores) in final_tunes.items())
        tunes=final_tunes[nonph][1]
        model=fit_time(d,e,t,zero,nonph,lam);models[ep]=model
        configs[ep]={'nonph':nonph,'ridge':lam,'inner_scores_both_structures':{str(a):scores for a,(chosen,scores) in final_tunes.items()},'outer_mean_nll':{str(a):float(oof[a][:,0].mean()) for a in [False,True,'selected']},'outer_mean_ibs':{str(a):float(oof[a][:,1].mean()) for a in [False,True,'selected']},'gradient_max':model['gradient_max']}
        for a in [False,True,'selected']:
            for i in range(len(d)):
                oofrows.append(dict(endpoint=ep,model='selected_inner' if a=='selected' else ('time_varying_call' if a else 'shared_time_effect'),csv_line=int(d.iloc[i].csv_line),expID=int(d.iloc[i].expID),event=int(e[i]),time=float(t[i]),nll=oof[a][i,0],ibs=oof[a][i,1],p60=oof[a][i,2]))
        p_oof=oof['selected'][:,2]
        order=np.argsort(p_oof)
        for b,ix in enumerate(np.array_split(order,5)):
            calibration.append(dict(endpoint=ep,bin=b,n=len(ix),mean_pred=float(p_oof[ix].mean()),observed=float(e[ix].mean())))
        h,s,p,rmst,med=time_curves(model,g)
        fitted_survival[ep]=s
        support=support_rows(d,g,e,t)
        boots=[];bootcurves=[]
        for bi,ix in enumerate(boot_indices):
            m=fit_time(d.iloc[ix],e[ix],t[ix],zero,nonph,lam)
            _,bs,bp,br,_=time_curves(m,g);boots.append(np.column_stack([bp,br]));bootcurves.append(bs)
        bootstrap_survival[ep]=np.asarray(bootcurves)
        boot=np.asarray(boots)
        low,high=np.quantile(boot,[.025,.975],axis=0) if bootstrap else (np.full((len(g),2),np.nan),np.full((len(g),2),np.nan))
        for i,r in g.iterrows():
            predictions.append(dict(**r.to_dict(),endpoint=ep,p60=p[i],p60_low=low[i,0],p60_high=high[i,0],rmst60_s=rmst[i],rmst60_low=low[i,1],rmst60_high=high[i,1],median_s=med[i],median_status='not_reached_by_60s' if np.isnan(med[i]) else 'reached',model='time_varying_call' if nonph else 'shared_time_effect',vocal_definition='post_calls_gt_0',approach_definition='flag',**support.iloc[i].to_dict()))
            curverows.extend([dict(**r.to_dict(),endpoint=ep,time=j,survival=s[i,j],cdf=1-s[i,j]) for j in range(61)])
        if ep in ['approach','any']:
            es,ts=endpoint(d,ep,True)
            ms=fit_time(d,es,ts,zero,nonph,lam)
            _,_,ps,rs,meds=time_curves(ms,g)
            for i,r in g.iterrows():sensitivity.append(dict(**r.to_dict(),endpoint=ep,definition='trust_approach_time',events=int(es.sum()),p60=ps[i],rmst60_s=rs[i],median_s=meds[i],delta_p60_vs_flag=ps[i]-p[i],delta_rmst_vs_flag=rs[i]-rmst[i]))
    pred=pd.DataFrame(predictions)
    # Separate endpoint fits are not guaranteed to satisfy union bounds.
    component_cdf=np.stack([1-fitted_survival[ep] for ep in ENDPOINTS[:3]])
    raw_any=1-fitted_survival['any']
    lower=np.max(component_cdf,axis=0);upper=np.minimum(1,np.sum(component_cdf,axis=0))
    projected=np.clip(raw_any,lower,upper)
    assert (np.diff(projected,axis=1)>=-1e-12).all()
    consistency=g.copy()
    consistency['raw_p_any_60']=raw_any[:,-1]
    consistency['lower_union_bound_60']=lower[:,-1];consistency['upper_union_bound_60']=upper[:,-1]
    consistency['coherence_violation_60']=(raw_any[:,-1]<lower[:,-1]-1e-12)|(raw_any[:,-1]>upper[:,-1]+1e-12)
    consistency['coherence_violation_any_time']=np.any(np.abs(projected-raw_any)>1e-12,axis=1)
    consistency['max_abs_projection_pp']=100*np.max(np.abs(projected-raw_any),axis=1)
    consistency.to_csv(out/'time_endpoint_consistency.csv',index=False)
    pred=pred.merge(consistency[['Context','CallType','Distance','coherence_violation_60','coherence_violation_any_time']],on=['Context','CallType','Distance'],validate='many_to_one')
    projected_table=g.copy()
    projected_table['endpoint']='any_union_projected_exploratory'
    projected_table['p60']=projected[:,-1]
    projected_table['rmst60_s']=(1-projected[:,:60]).sum(axis=1)
    projected_table['median_s']=np.where(np.any(projected>=.5,axis=1),(projected>=.5).argmax(axis=1),np.nan)
    projected_table['p60_raw']=raw_any[:,-1]
    projected_table['rmst60_raw_s']=fitted_survival['any'][:,:60].sum(axis=1)
    if bootstrap:
        bc=np.stack([1-bootstrap_survival[ep] for ep in ENDPOINTS[:3]])
        ba=1-bootstrap_survival['any']
        bproject=np.clip(ba,np.max(bc,axis=0),np.minimum(1,np.sum(bc,axis=0)))
        projected_table['p60_low'],projected_table['p60_high']=np.quantile(bproject[:,:,-1],[.025,.975],axis=0)
        projected_table['rmst60_low'],projected_table['rmst60_high']=np.quantile((1-bproject[:,:,:60]).sum(axis=2),[.025,.975],axis=0)
        np.savez_compressed(out/'time_projection_bootstrap.npz',component_p60=bc[:,:,:,-1],
            raw_any_p60=ba[:,:,-1],projected_p60=bproject[:,:,-1],
            projected_rmst=(1-bproject[:,:,:60]).sum(axis=2),
            resampled_expids=np.stack([d.expID.to_numpy()[ix][::2] for ix in boot_indices]))
    projected_table['method']='CDF_any projected to [max(CDF_heads,CDF_vocal,CDF_approach), min(1,sum component CDFs)]; exploratory, not a fitted joint time model'
    projected_table.to_csv(out/'time_any_projection_exploratory.csv',index=False)
    pd.DataFrame([dict(**g.iloc[i].to_dict(),time=j,cdf_raw=raw_any[i,j],lower_bound=lower[i,j],upper_bound=upper[i,j],cdf_projected=projected[i,j]) for i in range(len(g)) for j in range(61)]).to_csv(out/'time_any_projection_curves.csv',index=False)
    oof_component_cdf=np.stack([1-selected_oof_survival[ep] for ep in ENDPOINTS[:3]])
    oof_raw=1-selected_oof_survival['any']
    oof_projected=np.clip(oof_raw,np.max(oof_component_cdf,axis=0),np.minimum(1,np.sum(oof_component_cdf,axis=0)))
    oe,ot=endpoint(d,'any');rounded=np.ceil(ot).astype(int)
    oi=np.arange(len(d));prev=np.where(rounded>0,oof_projected[oi,np.maximum(rounded-1,0)],0)
    likelihood=np.where(oe,oof_projected[oi,rounded]-prev,1-oof_projected[:,-1])
    projection_oof=d[['csv_line','expID']].copy()
    projection_oof['event']=oe;projection_oof['time']=ot
    projection_oof['raw_p60']=oof_raw[:,-1];projection_oof['projected_p60']=oof_projected[:,-1]
    projection_oof['projected_nll']=-np.log(np.maximum(likelihood,1e-15))
    projection_oof['projected_brier60']=(oof_projected[:,-1]-oe)**2
    true_cdf=(ot[:,None]<=np.arange(61)[None,:])&(oe[:,None]==1)
    projection_oof['projected_ibs']=np.mean((oof_projected-true_cdf)**2,axis=1)
    projection_oof.to_csv(out/'time_any_projection_oof.csv',index=False)
    projection_metrics={'procedure':'Each outer fold selects structure and ridge using inner folds separately for each endpoint; matching outer-fold CDFs projected, no test outcome used in projection.',
        'nll':float(projection_oof.projected_nll.mean()),'integrated_brier':float(projection_oof.projected_ibs.mean()),'brier60':float(projection_oof.projected_brier60.mean()),'oof_zero_event_mass':int(np.sum((likelihood<1e-15)&(oe==1))),
        'raw_selected_nll':float(configs['any']['outer_mean_nll']['selected']),'raw_selected_ibs':float(configs['any']['outer_mean_ibs']['selected'])}
    (out/'time_any_projection_validation.json').write_text(json.dumps(projection_metrics,indent=2),encoding='utf-8')
    pred.to_csv(out/'time_representative.csv',index=False)
    pd.DataFrame(sensitivity).to_csv(out/'time_approach_sensitivity.csv',index=False)
    pd.DataFrame(kmrows).to_csv(out/'survival_km_curves.csv',index=False)
    pd.DataFrame(kmsummary).to_csv(out/'survival_km_summary.csv',index=False)
    pd.DataFrame(curverows).to_csv(out/'survival_representative_curves.csv',index=False)
    pd.DataFrame(cvrows).to_csv(out/'time_validation.csv',index=False)
    pd.DataFrame(oofrows).to_csv(out/'time_oof_predictions.csv',index=False)
    pd.DataFrame(calibration).to_csv(out/'time_calibration.csv',index=False)
    (out/'time_model_selection.json').write_text(json.dumps(configs,indent=2),encoding='utf-8')
    # Separate intensity: counts conditional on at least one call, plus coded durations.
    print('Intensity models',flush=True)
    positive=d[d.VocalNcalls>0].copy();countscores=[]
    for family in ['ztp','ztnb']:
        for f,(tr,te) in enumerate(folds):
            train=d.iloc[tr];train=train[train.VocalNcalls>0]
            test=d.iloc[te];test=test[test.VocalNcalls>0]
            m=fit_count(train,family);_,mu=predict_count(m,test)
            ll=-truncated_logpmf(test.VocalNcalls.to_numpy(),mu,m['size'])
            countscores.append(dict(family=family,fold=f,n=len(test),nll_sum=float(ll.sum()),mean_nll=float(ll.mean())))
    score=pd.DataFrame(countscores);tot=score.groupby('family').agg(n=('n','sum'),loss=('nll_sum','sum'));tot['mean']=tot.loss/tot.n
    family=tot['mean'].idxmin();cm=fit_count(positive,family);conditional,_=predict_count(cm,g)
    intensity=[];audit=[];idesc=[]
    for value in ['VocalNcalls','HeadsUpDuration','ApproachDuration']:
        for context,call in [(c,a) for c in CONTEXTS for a in CALLS]+[('all','all')]:
            sub=d if context=='all' else d[(d.Context==context)&(d.CallType==call)]
            vals=sub[value];pos=vals[vals>0]
            idesc.append(dict(variable=value,Context=context,CallType=call,n=len(vals),n_positive=len(pos),mean_all=vals.mean(),sd_all=vals.std(),median_all=vals.median(),q25_all=vals.quantile(.25),q75_all=vals.quantile(.75),mean_positive=pos.mean(),sd_positive=pos.std(),median_positive=pos.median(),max=vals.max(),n_at_60=int((vals==60).sum())))
    duration_models={}
    for name,col,lat,flag in [('heads','HeadsUpDuration','HeadsUpLatency','HeadsUpYesNo'),('approach','ApproachDuration','ApproachLatency','ApproachYesNo')]:
        sub=d[d[flag]==1]; recorded=sub[col].to_numpy(float);capped=np.minimum(recorded,60-sub[lat].to_numpy(float))
        duration_models[name]=(fit_duration(sub,recorded),fit_duration(sub,capped))
        conflict=d[(d[flag]==1)&(d[col]+d[lat]>60)]
        for _,r in conflict.iterrows():audit.append(dict(endpoint=name,csv_line=int(r.csv_line),expID=int(r.expID),latency=float(r[lat]),recorded_duration=float(r[col]),remaining_window_cap=float(60-r[lat])))
    bpcounts=[];bdurations={a:[] for a in duration_models}
    for ix in boot_indices:
        db=d.iloc[ix];cp=db[db.VocalNcalls>0]
        mb=fit_count(cp,family);bpcounts.append(predict_count(mb,g)[0])
        for ep,col,lat,flag in [('heads','HeadsUpDuration','HeadsUpLatency','HeadsUpYesNo'),('approach','ApproachDuration','ApproachLatency','ApproachYesNo')]:
            sub=db[db[flag]==1]
            mb=fit_duration(sub,sub[col]);bdurations[ep].append(60*expit(np.column_stack([np.ones(len(g)),features(g)])@mb))
    countlow,counthigh=np.quantile(bpcounts,[.025,.975],axis=0) if bootstrap else (conditional*np.nan,conditional*np.nan)
    for i,r in g.iterrows():
        vocalprob=float(pred[(pred.Context==r.Context)&(pred.CallType==r.CallType)&(pred.Distance==r.Distance)&(pred.endpoint=='vocal')].p60.iloc[0])
        intensity.append(dict(**r.to_dict(),measure='positive_vocal_count',conditional_mean=conditional[i],conditional_low=countlow[i],conditional_high=counthigh[i],unconditional_mean=vocalprob*conditional[i],conditional_capped_sensitivity=np.nan,model=family,scope='calls_given_post_calls_gt_0'))
        for ep in duration_models:
            x=np.r_[1,features(g.iloc[[i]])[0]];b,bc=duration_models[ep]
            low,high=np.quantile(np.asarray(bdurations[ep])[:,i],[.025,.975]) if bootstrap else (np.nan,np.nan)
            eventprob=float(pred[(pred.Context==r.Context)&(pred.CallType==r.CallType)&(pred.Distance==r.Distance)&(pred.endpoint==ep)].p60.iloc[0])
            intensity.append(dict(**r.to_dict(),measure=ep+'_recorded_duration_s',conditional_mean=60*expit(x@b),conditional_low=low,conditional_high=high,unconditional_mean=eventprob*60*expit(x@b),conditional_capped_sensitivity=60*expit(x@bc),model='fractional_logit_ridge1',scope='recorded_capped_duration_given_flag1'))
    intensity_frame=pd.DataFrame(intensity)
    common_support=pred[pred.endpoint=='any'][['Context','CallType','Distance','observed_context_call_n','observed_at_distance_n','exact_N8_baseline0_n','distance_extrapolation','group_extrapolation','any_extrapolation','support_distance_min','support_distance_max','support_npenguins_min','support_npenguins_max']]
    intensity_frame=intensity_frame.merge(common_support,on=['Context','CallType','Distance'],validate='many_to_one')
    positive_support=[]
    for _,r in intensity_frame.iterrows():
        source={'positive_vocal_count':'VocalNcalls','heads_recorded_duration_s':'HeadsUpDuration','approach_recorded_duration_s':'ApproachDuration'}[r.measure]
        same=(d.Context==r.Context)&(d.CallType==r.CallType)
        positive=d[source].gt(0)
        positive_support.append(dict(positive_n_context_call=int((same&positive).sum()),
            positive_n_exact_distance=int((same&positive&d.Distance.eq(r.Distance)).sum()),
            conditional_intensity_unsupported_no_events=bool((same&positive).sum()==0),
            calltype_no_positive_events=bool((d.CallType.eq(r.CallType)&positive).sum()==0)))
    intensity_frame=pd.concat([intensity_frame,pd.DataFrame(positive_support)],axis=1)
    # With no event anywhere for a call type, its positive-duration distribution is unidentified.
    # Preserve the numerical extrapolation for audit, but suppress it as a reportable mean.
    intensity_frame['borrowed_model_conditional_mean']=intensity_frame.conditional_mean
    unsupported=intensity_frame.calltype_no_positive_events
    intensity_frame.loc[unsupported,['conditional_mean','conditional_low','conditional_high','unconditional_mean','conditional_capped_sensitivity']]=np.nan
    intensity_frame.to_csv(out/'intensity_representative.csv',index=False)
    pd.DataFrame(idesc).to_csv(out/'intensity_observed.csv',index=False)
    pd.DataFrame(audit).to_csv(out/'intensity_duration_conflicts.csv',index=False)
    score.to_csv(out/'intensity_count_validation.csv',index=False)
    serial={ep:{**m,'beta':m['beta'].tolist()} for ep,m in models.items()}
    serial['count']={**cm,'beta':cm['beta'].tolist()};serial['durations']={ep:[a.tolist() for a in bs] for ep,bs in duration_models.items()}
    (out/'time_intensity_coefficients.json').write_text(json.dumps(serial,indent=2),encoding='utf-8')
    check={'representative_rows':len(pred),'expected_rows':144,'distinct_conditions':len(g),'p_valid':bool(pred.p60.between(0,1).all()),'rmst_valid':bool(pred.rmst60_s.between(0,60).all()),'fold_pair_overlap':False,'bootstrap_replicates':bootstrap,'bootstrap_unit':'expID pair; fixed selected model and penalty; excludes new-track and model-selection uncertainty','count_family':family,'count_cv_nll':tot['mean'].to_dict(),'duration_conflicts':len(audit),'coherence_violations_at_60':int(consistency.coherence_violation_60.sum()),'coherence_violations_any_time':int(consistency.coherence_violation_any_time.sum()),'max_projection_pp':float(consistency.max_abs_projection_pp.max()),'note':'Time endpoint fits separate from eight-state joint fit; p60 can differ. Raw independent timing estimates retained with coherence flags; projected-any table explicitly exploratory, bootstrap projected jointly using matching resamples. No before-after-net-increase onset is inferred from first-call latency.'}
    assert check['representative_rows']==144 and check['p_valid'] and check['rmst_valid']
    (out/'time_intensity_checks.json').write_text(json.dumps(check,ensure_ascii=False,indent=2),encoding='utf-8')
    write_methods(out,configs,check)
    return pred


def write_methods(out,configs,check):
    text='''# 首次行为等待时间与响应强度：方法和解释边界

**本队选择**：时间端点预先指定为首次抬头、播放后首次叫声、首次接近，及三个有效时间的最小值。没有按预测成绩挑一个事件来代替其他事件。主接近口径信标志，另信计时复算接近和任意行为。净增叫声缺逐声时间，因此没有把首次叫声延迟错误地当成净增启动延迟。每条无对应行为记录保留到60秒右删失；9条真实零秒抬头保留为零秒原子。

**原研究做法**：Code1 和 Supplementary3 分别拟合抬头时长的 hurdle 负二项、叫声数的 hurdle Poisson、接近的 Bernoulli；本队新增含删失时间分析。原研究表1将时长定义为第一只开始至最后一只停止，限60秒观察窗。数据却有3条抬头、7条接近的启动时间加时长超过60秒。故原编码时长及 min(记录时长,60-启动时间) 两种解释同时报告，不能宣称恢复了真实完整行为时长。

## 从 Cox 到离散时间

先运行 Efron 并列处理的 Cox 模型，协变量为情境、声型、距离、群体规模、播放前叫声；expID 聚类标准误和残差时间关系记入 time_cox_diagnostics.json。残差相关的 p 值仅是描述性筛查，不是整对校准的比例风险检验。接近对照无事件会造成分离；大量秒级并列及0秒观测也使连续时间精细解释受限。最终用正则化离散风险：0秒单独原子，正时间按(0,1]至(59,60]，事件时刻向上取整，保留60秒终点的删失；发声与接近在0秒的风险固定为0。对原始连续时刻的受限平均等待时间，纯取整误差在0至1秒内（模型误差另计）。

设 h_j(x)=logit^{-1}(a_bin(j)+x'b+I(j<=5)call'c)，S_j=prod_{k<=j}(1-h_k)。基线分段为0、1–2、3–5、6–10、11–20、21–40、41–60秒；有无时间×声型项两路比较。距离除以100，群体规模用log(N/8)，播放前叫声用log(1+count)，这些变换固定而非全数据估计。基线系数惩罚0.01，协变量岭惩罚在0.1、1、10中内层选。未观测晚期事件仍允许很小平滑风险，不能视为实测晚期响应。

按expID随机5折外层、3折内层，外层测试不含训练实验对；内层以完整记录的离散时间负对数似然选惩罚。另报告0–60秒积分Brier和60秒Brier。每个外层训练集内部同时挑选时间结构与惩罚，selected_inner折外成绩评估完整选择流程。最终结构也仅用全数据内层分数选择，并保留两种结构各自的折外成绩；很小的损失差不代表某结构显著优胜。时间模型、八组合模型分别拟合，其60秒概率允许不同；第4问使用联合模型概率表。

## 代表表读法

time_representative.csv含3情境×4声型×3距离×4端点=144行。固定8只、播放前叫声0；p60是60秒内至少一只发生对应行为的模型概率；rmst60_s=E[min(T,60)]是含无响应群体的60秒受限平均等待时间，不是仅回应者的平均延迟。数值越接近60，越常在窗内等不到。median_s空值并标not_reached_by_60s表示窗内中位数未达到，不能解释为无限或0秒。survival_km_summary另给原始连续时间的描述量及仅事件者中位数，两者不可混用。

95%区间为整对expID百分位bootstrap，固定选中的结构和惩罚，不涵盖重复音轨、新海浪音轨或模型选择不确定性。time_representative的observed_at_distance计数是同情境、同声型、同距离的实测支持，未固定群体规模和基线；exact_N8_baseline0_n才是精确条件匹配。no_exact_distance_sample表示无该距离直接观测，distance_extrapolation表示超同声型×情境距离范围；observed_zero是有试验但零事件，和无样本不同。after/mod/150m属于距离外推，searching/mod仅有1–4只的群体，固定8只另标group_extrapolation；两类都并入any_extrapolation。

## 独立时间端点的一致性检查与探索性补充

四个时间端点独立拟合，未强制P(任意行为)位于三端点并集的概率界内。time_endpoint_consistency.csv逐条件检查0–60秒全曲线，主表保留原模型输出并加coherence_violation标志，不能把这些独立边际拼成联合时间分布。time_any_projection_exploratory.csv是明确标注的探索性补充：在每一秒将原任意行为CDF投影到[max(F_H,F_V,F_A), min(1,F_H+F_V+F_A)]，据投影曲线重算p60、RMST和中位时间。四端点200次bootstrap使用相同实验对抽样，逐次投影后计算区间；这些区间同样不含模型选择与音轨不确定性。此投影满足边际并集界，但没有拟合事件间时间依赖，不等同于完整联合时间模型。time_any_projection_oof.csv另对同一外层折内按训练集选出的四端点曲线做投影，给出投影流程自己的折外NLL、积分Brier和Brier60，不能拿原始任意行为模型成绩当作投影成绩。

## 强度

正发声数使用零截断Poisson与零截断NB2对数似然（包括截断归一化）比较，固定岭惩罚1，按同一外层实验对验证。主选较低折外条件对数损失者。条件均值为已经叫过时的次数；无条件均值=该条件首次发声p60×正次数均值。时长用有事件记录的fractional-logit（duration/60，固定岭1）作探索性条件均值，保留0和60边界；原编码60秒不当作独立的真实完整持续时间。两项时长同时给截余窗敏感性，条件均值区间用相同整对bootstrap；无条件乘积没有单独区间，不拿条件区间充当无条件区间。每行另报同情境声型的阳性支持；若整个声型都没有该行为（海浪对照的接近），条件时长分布无法识别，报告均值留空，仅在borrowed_model_conditional_mean留存纯模型借力数值供审计，不能作实证结论。

所有CSV及数字均由本次Data02实跑生成；外部文献只支持设计与方法，不替代本次结果。
'''
    text+='\n## 实跑选模\n\n'+json.dumps(configs,ensure_ascii=False,indent=2)+'\n\n## 自动检查\n\n'+json.dumps(check,ensure_ascii=False,indent=2)+'\n'
    (out/'time_methods.md').write_text(text,encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--bootstrap',type=int,default=200)
    parser.add_argument('--root');parser.add_argument('--out');args=parser.parse_args()
    run(args.root,args.out,args.bootstrap)
