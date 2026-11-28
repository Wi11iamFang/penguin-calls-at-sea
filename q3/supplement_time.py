"""Matched-fold comparison of discrete risks and joint-probability two-part clocks."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_ndtr, ndtr
from .supplement_common import data, splits, SEED, LAMBDAS, OUT, paired_score_ci
from .joint import Joint, STATES, loss as joint_loss
from .time_intensity import features, fit_time, time_curves, endpoint, representative, support_rows

EPS=['heads','vocal','approach','any']
MODELS=['discrete_shared','discrete_nonph','two_part','discrete_selected','selected']
POINTS=np.array([3,10,30,60])
TGRID=np.arange(61)

def logdiff(a,b):
    return a+np.log(-np.expm1(np.minimum(b-a,-1e-15)))

def log_normal_range(a,b):
    # Use survival tails on the positive side to avoid catastrophic cancellation.
    return np.where(a>0,logdiff(log_ndtr(-a),log_ndtr(-b)),logdiff(log_ndtr(b),log_ndtr(a)))

def fit_clock(d,e,t,lam,zero):
    """Positive-time log-normal truncated to (0,60], plus a true-zero atom."""
    pos=(e==1)&(t>0); xx=np.column_stack([np.ones(len(d)),features(d)])
    x=xx[pos]; z=np.log(t[pos]+.5); lo=np.log(.5);hi=np.log(60.5)
    if len(z)==0: raise ValueError('No positive event times in training set')
    zero_mass=float(((e.astype(bool)&(t==0)).sum()+.5)/(e.sum()+1)) if zero else 0.
    penalty=np.r_[.01,np.repeat(lam,x.shape[1]-1)]
    start=np.r_[np.mean(z),np.zeros(x.shape[1]-1),np.log(max(.3,np.std(z)))]
    def objective(b):
        mu=x@b[:-1];sigma=np.exp(b[-1]);u=(z-mu)/sigma;a=(lo-mu)/sigma;c=(hi-mu)/sigma
        lognorm=log_normal_range(a,c)
        pa=np.exp(-.5*a*a-.5*np.log(2*np.pi)-lognorm)
        pc=np.exp(-.5*c*c-.5*np.log(2*np.pi)-lognorm)
        value=(b[-1]+.5*u*u+lognorm).sum()+.5*np.dot(penalty,b[:-1]**2)+.005*b[-1]**2
        gm=(mu-z)/sigma**2+(pa-pc)/sigma
        gs=np.sum(1-u*u+a*pa-c*pc)+.01*b[-1]
        grad=np.r_[x.T@gm+penalty*b[:-1],gs]
        return value,grad
    opt=minimize(objective,start,jac=True,method='L-BFGS-B',bounds=[(-8,8)]*x.shape[1]+[(-2.5,2.5)],options={'maxiter':700,'ftol':1e-10,'gtol':1e-6})
    if not opt.success: raise RuntimeError('Clock fit failed: '+str(opt.message))
    return {'beta':opt.x[:-1], 'sigma':float(np.exp(opt.x[-1])), 'zero_mass':zero_mass,
            'ridge':float(lam),'zero_atom_allowed':bool(zero),'iterations':int(opt.nit),'gradient_max':float(np.abs(opt.jac).max())}

def clock_cdf(model,d):
    x=np.column_stack([np.ones(len(d)),features(d)]);mu=x@model['beta'];s=model['sigma']
    lo=(np.log(.5)-mu)/s;hi=(np.log(60.5)-mu)/s
    z=(np.log(TGRID[1:]+.5)[None,:]-mu[:,None])/s
    values=np.exp(log_normal_range(lo[:,None],z)-log_normal_range(lo,hi)[:,None])
    values=np.clip(values,0,1)
    q=model['zero_mass'];cdf=np.column_stack([np.repeat(q,len(d)),q+(1-q)*values]);cdf[:,-1]=1.
    assert np.isfinite(cdf).all() and (np.diff(cdf,axis=1)>=-1e-9).all()
    return cdf

def metrics(cdf,e,t):
    truth=(t[:,None]<=TGRID)&e[:,None].astype(bool)
    error=(cdf-truth)**2
    rounded=np.ceil(t).astype(int);ii=np.arange(len(e));prev=np.where(rounded>0,cdf[ii,np.maximum(rounded-1,0)],0.)
    mass=np.where(e,cdf[ii,rounded]-prev,1-cdf[:,-1])
    return {'brier4':error[:,POINTS].mean(axis=1),'ibs':error.mean(axis=1),'brier60':error[:,-1],
            'brier0':error[:,0],'nll':-np.log(np.maximum(mass,1e-15)),'p60':cdf[:,-1],
            'zero_event_mass':((mass<1e-15)&(e==1)).astype(int)}

def occurrence_probabilities(p):
    return np.column_stack([p@STATES,1-p[:,0]])

def tune_joint(d):
    y=d.state_main.to_numpy(int);rows=[]
    for lam in LAMBDAS:
        pred=np.zeros((len(d),8))
        for tr,te in splits(d,3,inner=True):
            pred[te]=Joint('bernoulli',lam).fit(d.iloc[tr],y[tr]).predict(d.iloc[te])
        rows.append((joint_loss(y,pred),lam))
    best=min(rows)[1]
    return Joint('bernoulli',best).fit(d,y),best,rows

def prepare_occurrence(d):
    """Every inner holdout uses probability tuning confined to its own training data."""
    bank=[]
    for tr,te in splits(d,3,inner=True):
        a=d.iloc[tr].reset_index(drop=True);m,lam,scores=tune_joint(a)
        bank.append((tr,te,occurrence_probabilities(m.predict(d.iloc[te])),lam))
    full,lam,scores=tune_joint(d)
    return bank,full,lam,scores

def tune_endpoint(d,ep,bank):
    e,t=endpoint(d,ep);j=EPS.index(ep);zero=ep in ['heads','any'];rows=[]
    for model in MODELS[:3]:
        for lam in LAMBDAS:
            pred=np.zeros((len(d),61))
            for tr,te,pocc,_ in bank:
                if model=='two_part':
                    m=fit_clock(d.iloc[tr],e[tr],t[tr],lam,zero)
                    pred[te]=pocc[:,j,None]*clock_cdf(m,d.iloc[te])
                else:
                    m=fit_time(d.iloc[tr],e[tr],t[tr],zero,model=='discrete_nonph',lam)
                    pred[te]=1-time_curves(m,d.iloc[te])[1]
            sc=metrics(pred,e,t)
            rows.append({'model':model,'lambda':lam,'brier4':float(sc['brier4'].mean()),'nll':float(sc['nll'].mean())})
    tab=pd.DataFrame(rows).sort_values(['brier4','model','lambda'])
    choices={model:tab[tab.model==model].iloc[0].to_dict() for model in MODELS[:3]}
    choices['discrete_selected']=tab[tab.model!='two_part'].iloc[0].to_dict()
    choices['selected']=tab.iloc[0].to_dict()
    return choices,tab

def fit_endpoint(d,ep,choice):
    e,t=endpoint(d,ep);zero=ep in ['heads','any'];lam=choice['lambda'];model=choice['model']
    return fit_clock(d,e,t,lam,zero) if model=='two_part' else fit_time(d,e,t,zero,model=='discrete_nonph',lam)

def predict_endpoint(model,fit,d,pocc,j):
    return pocc[:,j,None]*clock_cdf(fit,d) if model=='two_part' else 1-time_curves(fit,d)[1]

def projected_any(curves):
    return np.clip(curves[3],np.max(curves[:3],axis=0),np.minimum(1,np.sum(curves[:3],axis=0)))

def curve_summary(cdf):
    return cdf[:,-1],(1-cdf[:,:60]).sum(axis=1),np.where((cdf>=.5).any(axis=1),(cdf>=.5).argmax(axis=1),np.nan)

def score_frame(d,curves):
    frames=[]
    for model,cc in curves.items():
        for j,ep in enumerate(EPS):
            e,t=endpoint(d,ep);m=metrics(cc[j],e,t)
            fr=d[['csv_line','expID','CallType','Context']].copy();fr['model']=model;fr['endpoint']=ep;fr['event']=e;fr['time']=t
            for k,v in m.items():fr[k]=v
            frames.append(fr)
        ccany=projected_any(cc);e,t=endpoint(d,'any');m=metrics(ccany,e,t)
        fr=d[['csv_line','expID','CallType','Context']].copy();fr['model']=model+'_union_projected';fr['endpoint']='any';fr['event']=e;fr['time']=t
        for k,v in m.items():fr[k]=v
        frames.append(fr)
    return pd.concat(frames,ignore_index=True)

def run(out=None,bootstrap=200):
    out=Path(out) if out else OUT/'time';out.mkdir(parents=True,exist_ok=True)
    d=data();g=representative();tuning=[];occrows=[];foldrows=[];selections=[]
    oof={m:np.zeros((4,len(d),61)) for m in MODELS}
    for fold,(tr,te) in enumerate(splits(d)):
        a=d.iloc[tr].reset_index(drop=True);bank,prob,plam,pscores=prepare_occurrence(a);testocc=occurrence_probabilities(prob.predict(d.iloc[te]))
        for value,lam in pscores:occrows.append({'outer_fold':fold,'joint_lambda':lam,'inner_joint_logloss':value,'selected':lam==plam})
        for i in te:foldrows.append({'csv_line':int(d.iloc[i].csv_line),'expID':int(d.iloc[i].expID),'fold':fold})
        for j,ep in enumerate(EPS):
            choice,tab=tune_endpoint(a,ep,bank);tab['endpoint']=ep;tab['outer_fold']=fold;tuning.append(tab)
            fits={m:fit_endpoint(a,ep,choice[m]) for m in MODELS[:3]}
            for name in MODELS:
                c=choice[name];oof[name][j,te]=predict_endpoint(c['model'],fits[c['model']],d.iloc[te],testocc,j)
                selections.append({'fold':fold,'endpoint':ep,'procedure':name,'selected_model':c['model'],'lambda':c['lambda'],'inner_brier4':c['brier4'],'occurrence_lambda':plam})
        print(f'time supplement outer fold {fold+1}/5',flush=True)
    scored=score_frame(d,oof);scored.to_csv(out/'oof_predictions.csv',index=False)
    calibration=[]
    for (ep,model),fr in scored.groupby(['endpoint','model']):
        bins=pd.qcut(fr.p60.rank(method='first'),5,labels=False)
        for b in range(5):
            sub=fr[bins==b];calibration.append({'endpoint':ep,'model':model,'bin':b,'n':len(sub),'predicted':sub.p60.mean(),'observed':sub.event.mean()})
    pd.DataFrame(calibration).to_csv(out/'calibration.csv',index=False)
    metric_names=['brier4','ibs','brier60','brier0','nll']
    summary=scored.groupby(['endpoint','model'])[metric_names].mean().reset_index()
    average=scored[scored.endpoint.isin(EPS[:3])].groupby(['model','expID','csv_line'])[metric_names].mean().reset_index();average['endpoint']='three_primary_average'
    summary=pd.concat([summary,average.groupby(['endpoint','model'])[metric_names].mean().reset_index()],ignore_index=True)
    summary.to_csv(out/'scores.csv',index=False)
    contrasts=[]
    for ep in EPS+['three_primary_average']:
        part=average if ep=='three_primary_average' else scored[scored.endpoint==ep]
        for model in ['two_part','selected']:
            for metric in metric_names:
                ci=paired_score_ci(part,metric,model,'discrete_selected')
                contrasts.append({'endpoint':ep,'model':model,'reference':'discrete_selected','metric':metric,**ci})
        if ep=='any':
            for model in MODELS:
                for metric in metric_names:
                    ci=paired_score_ci(part,metric,model+'_union_projected',model)
                    contrasts.append({'endpoint':ep,'model':model+'_union_projected','reference':model,'metric':metric,**ci})
    pd.DataFrame(contrasts).to_csv(out/'paired_score_differences.csv',index=False)
    np.savez_compressed(out/'oof_curves.npz',**oof,csv_line=d.csv_line.to_numpy(),expID=d.expID.to_numpy())
    pd.DataFrame(foldrows).to_csv(out/'outer_folds.csv',index=False)
    pd.concat(tuning).to_csv(out/'inner_tuning.csv',index=False)
    pd.DataFrame(occrows).to_csv(out/'occurrence_tuning.csv',index=False)
    pd.DataFrame(selections).to_csv(out/'outer_selections.csv',index=False)
    # Complete-data training selection still uses only internal training folds.
    bank,prob,plam,pscores=prepare_occurrence(d);pocc=occurrence_probabilities(prob.predict(g));configs={};fits={};fullcurves={m:[] for m in MODELS};fulltabs=[]
    for j,ep in enumerate(EPS):
        choice,tab=tune_endpoint(d,ep,bank);tab['endpoint']=ep;fulltabs.append(tab);configs[ep]=choice
        fits[ep]={m:fit_endpoint(d,ep,choice[m]) for m in MODELS[:3]}
        for name in MODELS:
            c=choice[name];fullcurves[name].append(predict_endpoint(c['model'],fits[ep][c['model']],g,pocc,j))
    fullcurves={m:np.array(v) for m,v in fullcurves.items()};pd.concat(fulltabs).to_csv(out/'full_tuning.csv',index=False)
    bootstrap_arrays={m:[] for m in ['two_part','discrete_selected','selected']};bootstrap_projection={m:[] for m in bootstrap_arrays}
    ids=d.expID.unique();rng=np.random.default_rng(SEED+655);drawids=[]
    for b in range(bootstrap):
        draw=rng.choice(ids,len(ids),replace=True);drawids.append(draw)
        ix=np.concatenate([np.flatnonzero(d.expID==v) for v in draw]);db=d.iloc[ix].reset_index(drop=True)
        pb=occurrence_probabilities(Joint('bernoulli',plam).fit(db,db.state_main.to_numpy(int)).predict(g));bc={m:[] for m in bootstrap_arrays}
        for j,ep in enumerate(EPS):
            needed={configs[ep][m]['model'] for m in bootstrap_arrays}
            bs={m:fit_endpoint(db,ep,configs[ep][m]) for m in needed}
            for name in bc:
                c=configs[ep][name];bc[name].append(predict_endpoint(c['model'],bs[c['model']],g,pb,j))
        for name in bc:
            cc=np.array(bc[name]);bootstrap_arrays[name].append(np.array([curve_summary(c)[:2] for c in cc]))
            bootstrap_projection[name].append(np.array(curve_summary(projected_any(cc))[:2]))
        if (b+1)%25==0:print(f'time supplement bootstrap {b+1}/{bootstrap}',flush=True)
    bootstrap_arrays={m:np.array(v) for m,v in bootstrap_arrays.items()};bootstrap_projection={m:np.array(v) for m,v in bootstrap_projection.items()}
    reps=[];curverows=[];coherence=[]
    for model,cc in fullcurves.items():
        lo=np.max(cc[:3],axis=0);hi=np.minimum(1,cc[:3].sum(axis=0));pr=projected_any(cc)
        for i,r in g.iterrows():coherence.append({**r.to_dict(),'model':model,'max_projection_pp':float(100*abs(pr[i]-cc[3,i]).max()),'violation_60':bool(cc[3,i,-1]<lo[i,-1]-1e-12 or cc[3,i,-1]>hi[i,-1]+1e-12),'max_p60_minus_joint':float(abs(cc[:,i,-1]-pocc[i]).max())})
        for j,ep in enumerate(EPS):
            e,t=endpoint(d,ep);support=support_rows(d,g,e,t);p,r,med=curve_summary(cc[j])
            for i,row in g.iterrows():
                rec={**row.to_dict(),**support.iloc[i].to_dict(),'model':model,'endpoint':ep,'p60':p[i],'rmst60_s':r[i],'median_s':med[i],'median_status':'not_reached_by_60s' if np.isnan(med[i]) else 'reached','joint_p60':pocc[i,j]}
                if bootstrap and model in bootstrap_arrays:
                    for k,nm in enumerate(['p60','rmst60']):rec[nm+'_low'],rec[nm+'_high']=np.quantile(bootstrap_arrays[model][:,j,k,i],[.025,.975])
                reps.append(rec)
                for tm in TGRID:curverows.append({**row.to_dict(),'model':model,'endpoint':ep,'time':int(tm),'cdf':cc[j,i,tm]})
        p,r,med=curve_summary(pr);e,t=endpoint(d,'any');support=support_rows(d,g,e,t)
        for i,row in g.iterrows():
            rec={**row.to_dict(),**support.iloc[i].to_dict(),'model':model+'_union_projected','endpoint':'any','p60':p[i],'rmst60_s':r[i],'median_s':med[i],'median_status':'not_reached_by_60s' if np.isnan(med[i]) else 'reached','joint_p60':pocc[i,3]}
            if bootstrap and model in bootstrap_projection:
                for k,nm in enumerate(['p60','rmst60']):rec[nm+'_low'],rec[nm+'_high']=np.quantile(bootstrap_projection[model][:,k,i],[.025,.975])
            reps.append(rec)
    pd.DataFrame(reps).to_csv(out/'representative.csv',index=False)
    pd.DataFrame(curverows).to_csv(out/'representative_curves.csv',index=False)
    pd.DataFrame(coherence).to_csv(out/'coherence.csv',index=False)
    if bootstrap:np.savez_compressed(out/'bootstrap_summary.npz',**bootstrap_arrays,**{m+'_projected':a for m,a in bootstrap_projection.items()},resampled_expids=np.array(drawids))
    coeff={'occurrence_lambda':plam,'occurrence_theta':prob.theta.tolist(),'occurrence_inner_scores':pscores,'choices':configs,'clocks':{}}
    for ep,ff in fits.items():coeff['clocks'][ep]={m:{k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in fit.items()} for m,fit in ff.items()}
    (out/'coefficients.json').write_text(json.dumps(coeff,ensure_ascii=False,indent=2),encoding='utf-8')
    result={'n_rows':len(d),'n_pairs':d.expID.nunique(),'bootstrap':bootstrap,'fold_seed':SEED,'inner_seed':SEED+17,
        'primary_metric':'Mean Brier at 3,10,30,60 s, then equal average over heads/vocal/approach; any reported separately.',
        'primary_scores':summary[summary.endpoint=='three_primary_average'].to_dict('records'),
        'primary_differences':[r for r in contrasts if r['endpoint']=='three_primary_average' and r['metric']=='brier4'],
        'selected_models':{ep:{name:configs[ep][name]['model'] for name in ['discrete_selected','selected']} for ep in EPS},
        'occurrence_lambda':plam,'zero_mass_floor_count':int(scored.zero_event_mass.sum()),'optimizer_failures':0,
        'interval_scope':'5000 full-pair fixed-OOF resamples for score differences; predictive intervals use matched full-pair refits, fixed selected family/penalties, exclude new track and selection uncertainty.',
        'recommendation':'Judge primary paired differences with interval and coherence; do not replace Q4 probabilities with time margins.'}
    (out/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    write_methods(out,result)
    validate_outputs(out)
    print(json.dumps(result['primary_scores'],ensure_ascii=False),flush=True)
    return result

def validate_outputs(out):
    out=Path(out);d=data();g=representative();checks=[]
    def check(name,value):
        ok=bool(value);checks.append({'check':name,'passed':ok})
        if not ok:raise AssertionError(name)
    stored=np.load(out/'oof_curves.npz');frame=pd.read_csv(out/'oof_predictions.csv')
    for model in MODELS:
        cc=stored[model];check(model+'_shape',cc.shape==(4,278,61))
        check(model+'_finite',np.isfinite(cc).all());check(model+'_range',((cc>=0)&(cc<=1+1e-12)).all())
        check(model+'_monotone',(np.diff(cc,axis=-1)>=-1e-12).all())
        for j,ep in enumerate(EPS):
            e,t=endpoint(d,ep);mm=metrics(cc[j],e,t);s=frame[(frame.model==model)&(frame.endpoint==ep)].sort_values('csv_line')
            for name in ['brier4','ibs','brier60','brier0','nll','p60']:check(model+'_'+ep+'_'+name,np.allclose(s[name],mm[name],atol=1e-11))
        pr=projected_any(cc);check(model+'_projection_monotone',(np.diff(pr,axis=-1)>=-1e-12).all())
        check(model+'_projection_lower',(pr>=cc[:3].max(axis=0)-1e-12).all())
        check(model+'_projection_upper',(pr<=np.minimum(1,cc[:3].sum(axis=0))+1e-12).all())
    ff=pd.read_csv(out/'outer_folds.csv');check('one_fold_per_pair',ff.groupby('expID').fold.nunique().eq(1).all())
    shared=pd.read_csv(OUT/'shared_outer_folds.csv');check('common_outer_folds',ff.sort_values('csv_line').reset_index(drop=True).equals(shared.sort_values('csv_line').reset_index(drop=True)))
    coef=json.loads((out/'coefficients.json').read_text(encoding='utf-8'));jp=Joint('bernoulli',coef['occurrence_lambda']);jp.theta=np.array(coef['occurrence_theta']);jp.k=9
    pp=occurrence_probabilities(jp.predict(g));reps=pd.read_csv(out/'representative.csv');check('representative_rows',len(reps)==900)
    for j,ep in enumerate(EPS):
        for model in MODELS:
            config=coef['choices'][ep][model];fit=coef['clocks'][ep][config['model']].copy();fit['beta']=np.array(fit['beta'])
            cc=predict_endpoint(config['model'],fit,g,pp,j);summary=curve_summary(cc)
            s=reps[(reps.model==model)&(reps.endpoint==ep)].reset_index(drop=True)
            for nm,v in zip(['p60','rmst60_s','median_s'],summary):check(model+'_'+ep+'_representative_'+nm,np.allclose(s[nm],v,equal_nan=True,atol=1e-10))
            if model=='two_part':check(ep+'_two_part_matches_joint',np.allclose(s.p60,pp[:,j],atol=1e-12))
    if (out/'bootstrap_summary.npz').exists():
        boot=np.load(out/'bootstrap_summary.npz')
        for model in ['two_part','discrete_selected','selected']:
            for j,ep in enumerate(EPS):
                s=reps[(reps.model==model)&(reps.endpoint==ep)].reset_index(drop=True)
                for k,nm in enumerate(['p60','rmst60']):
                    low,hi=np.quantile(boot[model][:,j,k,:],[.025,.975],axis=0)
                    check(model+'_'+ep+'_'+nm+'_low',np.allclose(s[nm+'_low'],low))
                    check(model+'_'+ep+'_'+nm+'_high',np.allclose(s[nm+'_high'],hi))
            s=reps[(reps.model==model+'_union_projected')].reset_index(drop=True)
            for k,nm in enumerate(['p60','rmst60']):
                low,hi=np.quantile(boot[model+'_projected'][:,k,:],[.025,.975],axis=0)
                check(model+'_projected_'+nm+'_low',np.allclose(s[nm+'_low'],low));check(model+'_projected_'+nm+'_high',np.allclose(s[nm+'_high'],hi))
    result={'passed':all(r['passed'] for r in checks),'n_checks':len(checks),'checks':checks}
    (out/'validation.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result

def write_methods(out,result):
    text='''# 同口径时间模型补充比较

主事件、原始行、基线调整与原分析相同：抬头旗标、播放后VocalNcalls>0、接近旗标，任意行为取有效首事件最早值。139对完整保留。外5内3来自共享supplement_common，未使用外层测试结局挑模型。

## 候选与公平比较

- discrete_shared/discrete_nonph：现有按秒离散风险，后者增早期≤5秒声型效应，惩罚0.1/1/10。
- two_part：八状态两两主效应Joint的边际P60乘条件时间CDF。发生部含log距离、log规模、log1p播放前叫声；内层按八格对数损失选罚。每个时间内折的发生部又仅在该内折训练数据中选罚，内折持出记录也不参与发生部调参。
- 条件正时延为log(T+0.5)截断正态，支持(0,60]；输入与离散风险的features完全一致（Distance/100等）以减少形状比较的混杂。发生部的log距离形式不同，是与现有联合模型衔接的选择；因此比较的是两套预测流程，不能仅归因于某一种时间分布。
- 抬头及任意行为具有独立0秒原子，其质量=(训练事件中0秒数+0.5)/(训练事件数+1)；声、近的0秒质量固定0。正时延拟合只用严格正事件；未发生记录完整进入发生部。截断正态系数岭惩罚0.1/1/10在时间内折Brier4中选择。
- discrete_selected在两种离散结构中训练内择优；selected在两种离散结构和two_part中训练内择优。各端点分开选择。所有候选及选择流程都独立保留折外成绩，不以全数据挑出的赢家成绩冒充流程评价。

主比较为3/10/30/60秒四点Brier平均，前三端点等权汇总；任意行为另报。附0–60秒逐秒平均Brier、60秒Brier、0秒Brier。负对数似然统一基于ceil秒区间质量：0秒原子、(k−1,k]概率增量和60秒行政删失质量；没有直接比较连续密度与离散概率。正时延参数用原始正时间的连续截断似然拟合，评分时转换为秒级区间质量。0秒显式诊断不会被3秒开始的主评分替代。

## 概率衔接与任意行为

two_part三个单行为及任意行为的P60均来自同一训练得到的八格分布，所以在60秒满足并集界；正时间CDF的任意行为仍可能越过单项并集界。每一流程另对任意CDF投影至[max单项CDF,min(1,单项CDF之和)]，保存原曲线及投影后独立折外评分。投影仅保证边际概率必要边界，不识别完整联合时间依赖。selected可能跨端点选择不同family，因此不自动保持P60联合一致；coherence.csv逐条件列出。

## 不确定性和代表预测

评分差区间为5000次完整expID对bootstrap，固定现有折外预测；它不是重新拟合或重新选模区间。预测区间来自200次整对重拟合（或命令给定次数），固定全数据训练内选中的结构与罚。所有端点用相同抽样，一次抽样后的四条曲线共同投影。区间不覆盖新音轨、唯一海浪录音之外的背景或模型选择不确定性。

代表条件固定8只、基线0，三情境×四声型×三距离，所有流程的P60、RMST60、窗内中位数及观测支持均保存；无样本、实测零事件、群体外推和距离外推保留。RMST按秒S(0)...S(59)求和，与旧离散模型一致，纯取整误差不超过1秒。

运行：python -m q3.supplement_time --bootstrap 200。旧q3及results/q3主结果不覆盖；本轮未自动更换Q4接口。
'''
    text+='\n## 实跑摘要\n\n```json\n'+json.dumps(result,ensure_ascii=False,indent=2)+'\n```\n'
    (out/'methods.md').write_text(text,encoding='utf-8')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--bootstrap',type=int,default=200);p.add_argument('--out');a=p.parse_args();run(a.out,a.bootstrap)
