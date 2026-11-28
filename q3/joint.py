"""Eight-state regression, nested grouped validation, and cluster uncertainty.

All likelihoods retain eight states, including unobserved states. No individual
penguin response or causal transition between states is inferred.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.model_selection import KFold

STATES = np.array([[int(c) for c in f'{i:03b}'] for i in range(8)])
PAIRS = STATES[:, [0, 0, 1]] * STATES[:, [1, 2, 2]]
CALLS = ['control', 'flat', 'mod', 'tv']
CONTEXTS = ['commuting', 'searching', 'after']
LAMBDAS = [0.1, 1., 10.]
FEATURES = ['intercept', 'searching', 'after', 'flat', 'mod', 'tv',
            'log_distance_50', 'log_npenguins_8', 'log1p_baseline_calls']

def design(d):
    return np.column_stack([np.ones(len(d)), *[(d.Context == c).astype(float) for c in CONTEXTS[1:]],
        *[(d.CallType == c).astype(float) for c in CALLS[1:]], np.log(d.Distance / 50),
        np.log(d.Npenguins / 8), np.log1p(d.VocalNcallsBefore)])

class Joint:
    def __init__(self, family='bernoulli', lam=1.):
        self.family, self.lam = family, lam

    def fit(self, d, y, weights=None):
        X = design(d); n, k = X.shape; y = np.asarray(y, int)
        w = np.ones(n) if weights is None else np.asarray(weights)
        if self.family == 'multinomial':
            shape = (k, 7); pen = np.ones(shape); pen[0] = .05
        else:
            shape = (k, 3); pen = np.r_[np.tile(np.array([.05] + [1.]*(k-1))[:,None],(1,3)).ravel(), np.ones(3)]
        pen = pen.ravel()
        def fun(theta):
            if self.family == 'multinomial':
                logits = np.column_stack([np.zeros(n), X @ theta.reshape(shape)])
            else:
                logits = X @ theta[:-3].reshape(shape) @ STATES.T + PAIRS @ theta[-3:]
            lp = logits - logsumexp(logits, axis=1)[:,None]
            r = np.exp(lp); r[np.arange(n),y] -= 1; r *= w[:,None]
            if self.family == 'multinomial': grad = (X.T @ r[:,1:]).ravel()
            else: grad = np.r_[(X.T @ (r @ STATES)).ravel(), (r @ PAIRS).sum(axis=0)]
            return -np.dot(w,lp[np.arange(n),y]) + .5*self.lam*np.dot(pen,theta**2), grad + self.lam*pen*theta
        res = minimize(fun, np.zeros(len(pen)), jac=True, method='L-BFGS-B',
                       options={'maxiter':1200, 'ftol':1e-10, 'gtol':1e-6})
        if not res.success: raise RuntimeError(str(res.message))
        self.theta=res.x; self.k=k; self.converged=True
        return self

    def predict(self,d):
        X=design(d)
        if self.family=='multinomial': logits=np.column_stack([np.zeros(len(d)),X @ self.theta.reshape(self.k,7)])
        else: logits=X @ self.theta[:-3].reshape(self.k,3) @ STATES.T + PAIRS @ self.theta[-3:]
        p=np.exp(logits-logsumexp(logits,axis=1)[:,None])
        assert np.all(p>=0) and np.allclose(p.sum(axis=1),1)
        return p

def folds(d, group='expID', n=5, seed=20261126):
    ids=np.sort(d[group].unique())
    for tr,te in KFold(n_splits=n,shuffle=True,random_state=seed).split(ids):
        a=np.flatnonzero(d[group].isin(ids[tr])); b=np.flatnonzero(d[group].isin(ids[te]))
        assert not set(d.iloc[a].expID)&set(d.iloc[b].expID)
        yield a,b

def loss(y,p): return float(-np.log(np.clip(p[np.arange(len(y)),np.asarray(y,int)],1e-15,1)).mean())

def tune(d,y,group='expID',n=3):
    rows=[]
    splits=list(folds(d,group,n))
    for f in ['bernoulli','multinomial']:
        for lam in LAMBDAS:
            pred=np.zeros((len(d),8))
            for tr,te in splits:
                pred[te]=Joint(f,lam).fit(d.iloc[tr],np.asarray(y)[tr]).predict(d.iloc[te])
            rows.append({'family':f,'lambda':lam,'log_loss':loss(y,pred)})
    return pd.DataFrame(rows).sort_values(['log_loss','family','lambda'])

def validate(d,y,out,group='expID',label='pair'):
    predictions={f:np.zeros((len(d),8)) for f in ['bernoulli','multinomial','selected','baseline']}
    assignments=[]; tuning=[]
    for fold,(tr,te) in enumerate(folds(d,group)):
        a=d.iloc[tr].reset_index(drop=True); yy=np.asarray(y)[tr]
        tab=tune(a,yy,group); tab['outer_fold']=fold; tuning.append(tab)
        for f in ['bernoulli','multinomial']:
            best=tab[tab.family==f].iloc[0]
            predictions[f][te]=Joint(f,best['lambda']).fit(a,yy).predict(d.iloc[te])
        predictions['selected'][te]=predictions[tab.iloc[0].family][te]
        predictions['baseline'][te]=(np.bincount(yy,minlength=8)+.5)/(len(yy)+4)
        for i in te: assignments.append({'row_id':int(i),'expID':int(d.iloc[i].expID),'fold':fold,'group':d.iloc[i][group]})
        print(f'joint {label} fold {fold+1}/5',flush=True)
    pd.DataFrame(assignments).to_csv(out/f'joint_{label}_folds.csv',index=False)
    pd.concat(tuning).to_csv(out/f'joint_{label}_inner_tuning.csv',index=False)
    scores=[]; cal=[]; counts=[]
    for f,p in predictions.items():
        scores.append({'validation':label,'family':f,'log_loss':loss(y,p),'brier8':float(np.mean(np.sum((p-np.eye(8)[y])**2,axis=1)))})
        pred=d[['expID','csv_line','CallType','Context']].copy(); pred['state']=y
        for k in range(8): pred[f'p_{k:03b}']=p[:,k]
        pred.to_csv(out/f'joint_oof_{label}_{f}.csv',index=False)
        for k in range(8): counts.append({'family':f,'state':f'{k:03b}','observed':int((y==k).sum()),'oof_expected':float(p[:,k].sum())})
        for endpoint,mask in [('heads',STATES[:,0]),('vocal',STATES[:,1]),('approach',STATES[:,2]),('any',np.arange(8)>0)]:
            pp=p@mask; obs=np.asarray(mask)[y]
            bins=pd.qcut(pd.Series(pp).rank(method='first'),5,labels=False)
            for b in range(5):
                take=np.asarray(bins==b); cal.append({'family':f,'endpoint':endpoint,'bin':b,'n':int(take.sum()),'predicted':float(pp[take].mean()),'observed':float(obs[take].mean())})
    pd.DataFrame(scores).to_csv(out/f'joint_{label}_scores.csv',index=False)
    pd.DataFrame(counts).to_csv(out/f'joint_{label}_eight_counts.csv',index=False)
    pd.DataFrame(cal).to_csv(out/f'joint_{label}_calibration.csv',index=False)
    return scores

def grid(distances):
    return pd.DataFrame([{'Context':c,'CallType':t,'Distance':r,'Npenguins':8,'VocalNcallsBefore':0}
                        for c in CONTEXTS for r in distances for t in CALLS])

def support(d,g,y):
    rows=[]
    for row in g.itertuples():
        m=(d.Context==row.Context)&(d.CallType==row.CallType); sub=d[m]
        exact=m&(d.Distance==row.Distance); full=exact&(d.Npenguins==8)&(d.VocalNcallsBefore==0)
        dist_out=not(sub.Distance.min()<=row.Distance<=sub.Distance.max())
        n_out=not(sub.Npenguins.min()<=8<=sub.Npenguins.max())
        r={'stratum_n':len(sub),'distance_min':sub.Distance.min(),'distance_max':sub.Distance.max(),
           'group_min':sub.Npenguins.min(),'group_max':sub.Npenguins.max(),
           'distance_extrapolation':dist_out,'group_extrapolation':n_out,
           'distance_cell_n':int(exact.sum()),'exact_condition_n':int(full.sum()),
           'distance_cell_any':int((np.asarray(y)[exact]>0).sum()),'exact_condition_any':int((np.asarray(y)[full]>0).sum()),
           'support_label':'distance_extrapolation' if dist_out else ('group_extrapolation' if n_out else ('observed_distance' if exact.any() else 'interpolation_no_exact_distance'))}
        for k in range(8): r[f'observed_{k:03b}']=int((np.asarray(y)[exact]==k).sum())
        rows.append(r)
    return pd.DataFrame(rows)

def add_probs(g,p):
    g=g.copy()
    for k in range(8): g[f'p_{k:03b}']=p[:,k]
    for nm,mask in [('heads',STATES[:,0]),('vocal',STATES[:,1]),('approach',STATES[:,2]),('any',np.arange(8)>0)]: g['p_'+nm]=p@mask
    return g

def run(root,out,bootstrap=300):
    from .audit import load_data
    root=Path(root); out=Path(out); out.mkdir(parents=True,exist_ok=True)
    d=load_data(root).reset_index(drop=True); y=d.state_main.to_numpy(int)
    validate(d,y,out); validate(d,y,out,'pair_track','track')
    choice=tune(d,y,n=5); choice.to_csv(out/'joint_full_tuning.csv',index=False)
    best=choice.iloc[0]; family=best.family; lam=float(best['lambda'])
    g=grid(sorted(set(range(5,201,5))|{50,100,150})); rep=g.Distance.isin([50,100,150]).to_numpy()
    model=Joint(family,lam).fit(d,y); pred=model.predict(g)
    result=add_probs(g,pred); result=pd.concat([result,support(d,g,y)],axis=1)
    result['vocal_definition']='post_calls_gt_0'; result['approach_definition']='flag'; result['model']=family
    result['source']='model_adjusted_prediction'; result['baseline_condition']='VocalNcallsBefore=0'
    logs=[]; rng=np.random.default_rng(20261126); draws_saved={}
    for scheme,group in [('pair','expID'),('track','pair_track')]:
        ids=d[group].unique(); draws=[]
        for b in range(bootstrap):
            counts=pd.Series(rng.choice(ids,len(ids),replace=True)).value_counts()
            w=d[group].map(counts).fillna(0).to_numpy()
            p=Joint(family,lam).fit(d,y,weights=w).predict(g); draws.append(p)
            if (b+1)%50==0: print(f'joint bootstrap {scheme}: {b+1}/{bootstrap}',flush=True)
        draws=np.array(draws); draws_saved[scheme]=draws
        for k in range(8):
            result[f'p_{k:03b}_{scheme}_lo']=np.quantile(draws[:,:,k],.025,axis=0)
            result[f'p_{k:03b}_{scheme}_hi']=np.quantile(draws[:,:,k],.975,axis=0)
        for nm,mask in [('heads',STATES[:,0]),('vocal',STATES[:,1]),('approach',STATES[:,2]),('any',np.arange(8)>0)]:
            marg=draws@mask
            result[f'p_{nm}_{scheme}_lo']=np.quantile(marg,.025,axis=0); result[f'p_{nm}_{scheme}_hi']=np.quantile(marg,.975,axis=0)
        logs.append({'scheme':scheme,'clusters':len(ids),'replicates':bootstrap,'failed':0})
    result.to_csv(out/'q4_conditional_probabilities.csv',index=False,encoding='utf-8-sig')
    result[rep].to_csv(out/'joint_representative.csv',index=False,encoding='utf-8-sig')
    delta=[]
    for i,r in result[rep & (g.CallType!='control')].iterrows():
        j=g.index[(g.Context==r.Context)&(g.Distance==r.Distance)&(g.CallType=='control')][0]
        for k in range(8):
            row={'Context':r.Context,'CallType':r.CallType,'Distance':r.Distance,'state':f'{k:03b}',
                 'p_call':pred[i,k],'p_control':pred[j,k],'delta_pp':100*(pred[i,k]-pred[j,k]),
                 'distance_extrapolation':r.distance_extrapolation,'group_extrapolation':r.group_extrapolation}
            for scheme,draws in draws_saved.items():
                a=100*(draws[:,i,k]-draws[:,j,k]); row[scheme+'_lo']=np.quantile(a,.025); row[scheme+'_hi']=np.quantile(a,.975)
            delta.append(row)
    pd.DataFrame(delta).to_csv(out/'joint_contrasts.csv',index=False,encoding='utf-8-sig')
    sensitivity=[]
    for definition,yy in [('original_vocal',d.state_original.to_numpy(int)),('approach_time',4*d.h.to_numpy(int)+2*d.v_any.to_numpy(int)+d.a_time.to_numpy(int))]:
        alt_choice=tune(d,yy,n=5); bb=alt_choice.iloc[0]
        alt_choice.to_csv(out/f'joint_{definition}_tuning.csv',index=False)
        alt=Joint(bb.family,float(bb['lambda'])).fit(d,yy); pp=alt.predict(g)
        res=add_probs(g,pp); res=pd.concat([res,support(d,g,yy)],axis=1); res['definition']=definition
        res.to_csv(out/f'joint_{definition}_probabilities.csv',index=False,encoding='utf-8-sig')
        sensitivity.append({'definition':definition,'family':bb.family,'lambda':float(bb['lambda']),
            'max_abs_representative_probability_change':float(abs(pp[rep]-pred[rep]).max()),
            'mean_abs_representative_probability_change':float(abs(pp[rep]-pred[rep]).mean())})
    # Same full-sample covariates, alternative structural family (no new tuning on test folds).
    for f in ['bernoulli','multinomial']:
        a=choice[choice.family==f].iloc[0]; pp=Joint(f,float(a['lambda'])).fit(d,y).predict(g)
        add_probs(g[rep].reset_index(drop=True),pp[rep]).to_csv(out/f'joint_candidate_{f}_representative.csv',index=False)
    metadata={'family':family,'lambda':lam,'features':FEATURES,'states':'HVA, 000..111',
        'theta':model.theta.tolist(),'bootstrap':logs,'sensitivity':sensitivity,
        'interval_scope':'Percentile 95%, fixed selected architecture and lambda. Pair bootstrap clusters expID; track bootstrap clusters natural PlaybackTrack and includes its paired controls. Both condition on the single control recording; neither represents new control recordings or unobserved animal identity.',
        'covariates':'Additive main effects; fixed log physical scaling; no fitted preprocessing; baseline=0 for every scenario.',
        'validation':'5 outer grouped folds; 3 inner grouped folds; all architecture/penalty choice inside training; final fit chosen by full-data 5-fold CV.'}
    (out/'joint_model.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:metadata[k] for k in ['family','lambda','sensitivity']},ensure_ascii=False),flush=True)
    return result

if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser(); a.add_argument('--bootstrap',type=int,default=300); args=a.parse_args()
    repo=Path(__file__).resolve().parents[1]; run(repo,repo/'results/q3',args.bootstrap)
