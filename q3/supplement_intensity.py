"""Out-of-pair intensity validation against useful mean baselines.

Preserves original Q3 outputs. Run python -m q3.supplement_intensity.
"""
from pathlib import Path
import argparse
import hashlib
import json
import time
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from .supplement_common import data, splits, OUT, SEED, LAMBDAS
from . import time_intensity as old

FIELDS=['VocalNcalls','HeadsUpDuration','ApproachDuration','VocalRelNCalls',
        'HeadsUpDuration_capped','ApproachDuration_capped']
ENDPOINT={'VocalNcalls':'vocal','VocalRelNCalls':'vocal','HeadsUpDuration':'heads',
          'ApproachDuration':'approach','HeadsUpDuration_capped':'heads','ApproachDuration_capped':'approach'}
PRIMARY=FIELDS[:3]
MODELS=['train_mean','stimulus_mean','hurdle_shared','hurdle_callslopes']
OPT_LOG=[]

def prepare():
    d=data()
    for a in ['HeadsUp','Approach']:
        d[a+'Duration_capped']=np.where(d[a+'YesNo'].eq(1),
            np.minimum(d[a+'Duration'],60-d[a+'Latency'].fillna(60)),0)
    return d

def xmatrix(d,model='hurdle_shared'):
    x=np.column_stack([np.ones(len(d)),old.features(d)])
    if model=='hurdle_callslopes':
        # Added deviations around the shared linear distance / log-size effects.
        x=np.column_stack([x,x[:,3:6]*x[:,6,None],x[:,3:6]*x[:,7,None]])
    return x

def fit_glm(x,y,family,lam,tag):
    # A common positive penalty on the intercept also handles all-zero occurrence.
    pen=np.r_[.01,np.repeat(lam,x.shape[1]-1)]
    start=np.zeros(x.shape[1]);m=float(np.mean(y))
    start[0]=np.log((m+.005)/(1-m+.005)) if family=='fractional' else np.log(max(m,.01))
    def fun(b):
        eta=x@b
        if family=='fractional': mu=expit(eta);values=np.logaddexp(0,eta)-y*eta
        else: mu=np.exp(eta);values=mu-y*eta
        return float(values.sum()+.5*np.dot(pen,b*b)),x.T@(mu-y)+pen*b
    res=minimize(fun,start,jac=True,method='L-BFGS-B',bounds=[(-12,12)]*len(start),
                 options={'maxiter':1000,'ftol':1e-11,'gtol':1e-6})
    OPT_LOG.append({'tag':tag,'success':bool(res.success),'iterations':int(res.nit),'max_gradient':float(abs(res.jac).max())})
    if not res.success:raise RuntimeError(str(res.message))
    return res.x

def fit(d,field,model,lam=1.):
    y=d[field].to_numpy(float);hit=y>0
    if model in ['train_mean','stimulus_mean']:
        pool=float(y[hit].mean()) if hit.any() else 0.
        records={'all':(float(hit.mean()),pool)}
        if model=='stimulus_mean':
            for call in old.CALLS:
                z=y[d.CallType.eq(call)]
                records[call]=(float(np.mean(z>0)) if len(z) else float(hit.mean()),
                               float(z[z>0].mean()) if (z>0).any() else pool)
        return {'model':model,'means':records,'field':field}
    x=xmatrix(d,model); occurrence=fit_glm(x,hit.astype(float),'fractional',lam,field+':occurrence')
    if not hit.any():return {'model':model,'field':field,'occurrence':occurrence,'positive':None,'pool':0.}
    target=y[hit]/60 if 'Duration' in field else y[hit]-1
    positive=fit_glm(x[hit],target,'fractional' if 'Duration' in field else 'poisson',lam,field+':positive')
    return {'model':model,'field':field,'occurrence':occurrence,'positive':positive,'lambda':lam}

def predict(m,d):
    if m['model'] in ['train_mean','stimulus_mean']:
        a=np.array([m['means'].get(call,m['means']['all']) if m['model']=='stimulus_mean' else m['means']['all'] for call in d.CallType])
        p,k=a[:,0],a[:,1]
    else:
        x=xmatrix(d,m['model']);p=expit(x@m['occurrence'])
        if m['positive'] is None:k=np.repeat(m['pool'],len(d))
        else:k=60*expit(x@m['positive']) if 'Duration' in m['field'] else 1+np.exp(x@m['positive'])
    return p,k,p*k

def tune(d,field):
    y=d[field].to_numpy(float);rows=[]
    for name in MODELS:
        for lam in ([0.] if name.endswith('mean') else LAMBDAS):
            vals=[]
            for tr,te in splits(d,n=3,inner=True):
                p,k,mean=predict(fit(d.iloc[tr],field,name,lam),d.iloc[te])
                vals.extend((mean-y[te])**2)
            rows.append({'model':name,'lambda':lam,'inner_mse':float(np.mean(vals))})
    return pd.DataFrame(rows).sort_values(['inner_mse','model','lambda']).reset_index(drop=True)

def legacy_positive(d,field,family):
    z=d[d[field]>0].copy()
    if 'Duration' in field:return ('duration',old.fit_duration(z,z[field]))
    z['VocalNcalls']=z[field]
    return ('count',old.fit_count(z,family))

def legacy_predictions(d,g,field,family,clock):
    kind,m=legacy_positive(d,field,family)
    if kind=='count':k=old.predict_count(m,g)[0]
    else:k=60*expit(xmatrix(g)@m)
    p=old.time_curves(clock,g)[2]
    return p,k,p*k

def score(oof):
    ids=np.sort(oof.expID.unique());n=len(ids)
    draws=np.random.default_rng(SEED+81).multinomial(n,np.repeat(1/n,n),size=5000)
    rows=[];comparisons=[]
    for field in FIELDS:
        allrows=oof[oof.field.eq(field)]
        for population,column in [('all','mean_all'),('positive','mean_positive')]:
            s=allrows if population=='all' else allrows[allrows.observed>0]
            truth=s[['csv_line','expID','observed']].drop_duplicates().set_index('csv_line')
            pred=s.pivot(index='csv_line',columns='model',values=column)
            truth=truth.loc[pred.index]
            error=pred.sub(truth.observed,axis=0)
            count=truth.groupby('expID').size().reindex(ids,fill_value=0).to_numpy()
            sq=(error**2).groupby(truth.expID).sum().reindex(ids,fill_value=0)
            ab=abs(error).groupby(truth.expID).sum().reindex(ids,fill_value=0)
            point_rmse=np.sqrt((error**2).mean());point_mae=abs(error).mean()
            b_rmse=np.sqrt((draws@sq.to_numpy())/(draws@count)[:,None])
            b_mae=(draws@ab.to_numpy())/(draws@count)[:,None]
            for j,model in enumerate(pred.columns):
                rows.append({'field':field,'population':population,'model':model,'n':len(pred),
                             'rmse':point_rmse[model],'mae':point_mae[model]})
                for ref in ['train_mean','stimulus_mean']:
                    k=pred.columns.get_loc(ref)
                    for metric,pt,boot in [('rmse',point_rmse,b_rmse),('mae',point_mae,b_mae)]:
                        delta=boot[:,j]-boot[:,k];lo,hi=np.quantile(delta,[.025,.975])
                        comparisons.append({'field':field,'population':population,'model':model,'reference':ref,'metric':metric,
                           'difference':pt[model]-pt[ref],'low':lo,'high':hi,'bootstrap':5000})
    return pd.DataFrame(rows),pd.DataFrame(comparisons)

def support(d,g,field):
    rows=[]
    for r in g.itertuples():
        sub=d[(d.Context==r.Context)&(d.CallType==r.CallType)];same=sub[sub.Distance==r.Distance]
        exact=same[(same.Npenguins==8)&(same.VocalNcallsBefore==0)]
        rows.append({'context_call_n':len(sub),'context_call_positive':int(sub[field].gt(0).sum()),
            'distance_n':len(same),'distance_positive':int(same[field].gt(0).sum()),'exact_condition_n':len(exact),
            'exact_condition_positive':int(exact[field].gt(0).sum()),
            'distance_extrapolation':not(sub.Distance.min()<=r.Distance<=sub.Distance.max()),
            'group_extrapolation':not(sub.Npenguins.min()<=r.Npenguins<=sub.Npenguins.max()),
            'calltype_positive_n':int(d.loc[d.CallType==r.CallType,field].gt(0).sum())})
    return pd.DataFrame(rows)

def serialize(m):
    return {k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in m.items()}

def run(out=None,bootstrap=200):
    out=Path(out) if out is not None else OUT/'intensity';out.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter();d=prepare();g=old.representative();oof=[];tuning=[];selections=[];clock_cache={}
    outer=list(splits(d))
    # Freeze the former full-data configuration as a diagnostic comparator. It is
    # refit on each outer training set; no saved full-data predictions are used.
    for ep in ['heads','vocal','approach']:
        e,t=old.endpoint(d,ep)
        for f,(tr,te) in enumerate(outer):
            clock_cache[(ep,f)]=old.fit_time(d.iloc[tr],e[tr],t[tr],ep=='heads',ep!='approach',1.)
    for field in FIELDS:
        print('Intensity supplementary:',field,flush=True)
        for fold,(tr,te) in enumerate(outer):
            train,test=d.iloc[tr].reset_index(drop=True),d.iloc[te]
            candidates=tune(train,field);candidates['field']=field;candidates['outer_fold']=fold;tuning.append(candidates)
            best=candidates.iloc[0];predictions={}
            for name in MODELS:
                choice=candidates[candidates.model==name].iloc[0]
                fitted=fit(train,field,name,float(choice['lambda']))
                predictions[name]=predict(fitted,test)
            predictions['selected_inner']=predictions[best.model]
            selections.append({'field':field,'outer_fold':fold,'model':best.model,'lambda':float(best['lambda']),'inner_mse':best.inner_mse})
            if field in PRIMARY or 'capped' in field:
                for family in (['ztp','ztnb'] if field=='VocalNcalls' else ['duration']):
                    name='legacy_fixed_'+family
                    predictions[name]=legacy_predictions(train,test,field,family,clock_cache[(ENDPOINT[field],fold)])
            for name,(p,k,m) in predictions.items():
                frame=test[['csv_line','expID','CallType','Context','Distance','Npenguins','VocalNcallsBefore']].copy()
                frame['field']=field;frame['model']=name;frame['fold']=fold;frame['observed']=test[field]
                frame['p_positive']=p;frame['mean_positive']=k;frame['mean_all']=m
                frame['positive_calltype_training_n']=[int(train.loc[train.CallType.eq(c),field].gt(0).sum()) for c in test.CallType]
                oof.append(frame)
    oof=pd.concat(oof,ignore_index=True)
    assert not oof.duplicated(['field','model','csv_line']).any()
    oof.to_csv(out/'oof_predictions.csv',index=False)
    pd.concat(tuning).to_csv(out/'inner_tuning.csv',index=False)
    pd.DataFrame(selections).to_csv(out/'outer_selections.csv',index=False)
    scores,comparisons=score(oof);scores.to_csv(out/'scores.csv',index=False);comparisons.to_csv(out/'paired_differences.csv',index=False)
    rng=np.random.default_rng(SEED+92);ids=np.sort(d.expID.unique())
    samples=[rng.choice(ids,len(ids),replace=True) for _ in range(bootstrap)]
    indexes=[np.concatenate([np.flatnonzero(d.expID.to_numpy()==i) for i in s]) for s in samples]
    allrep=[];fulltuning=[];coefs={};selection_summary=[];boot_export={}
    for field in FIELDS:
        candidates=tune(d,field);candidates['field']=field;fulltuning.append(candidates);best=candidates.iloc[0]
        chosen=fit(d,field,best.model,float(best['lambda']));coefs[field]=serialize(chosen)
        q,k,m=predict(chosen,g);ss=support(d,g,field)
        for name in MODELS:
            c=candidates[candidates.model==name].iloc[0];p0,k0,m0=predict(fit(d,field,name,float(c['lambda'])),g)
            frame=pd.concat([g.copy(),ss],axis=1);frame['field']=field;frame['model']=name
            frame['p_positive']=p0;frame['mean_positive']=k0;frame['mean_all']=m0
            allrep.append(frame)
        draws=[]
        for b,ix in enumerate(indexes):
            fitted=fit(d.iloc[ix],field,best.model,float(best['lambda']))
            draws.append(np.column_stack(predict(fitted,g)))
        draws=np.asarray(draws)
        if bootstrap:
            lower,upper=np.quantile(draws,[.025,.975],axis=0);boot_export[field]=draws
        else:lower=upper=np.full((len(g),3),np.nan)
        frame=pd.concat([g.copy(),ss],axis=1);frame['field']=field;frame['model']='selected_full';frame['selected_model']=best.model;frame['lambda']=float(best['lambda'])
        for j,(col,point) in enumerate([('p_positive',q),('mean_positive',k),('mean_all',m)]):
            frame[col]=point;frame[col+'_low']=lower[:,j];frame[col+'_high']=upper[:,j]
        frame['borrowed_conditional_mean']=frame.mean_positive
        empty=frame.calltype_positive_n.eq(0)
        frame.loc[empty,['mean_positive','mean_positive_low','mean_positive_high']]=np.nan
        frame['conditional_not_identified']=empty
        allrep.append(frame)
        selection_summary.append({'field':field,'selected_model':best.model,'lambda':float(best['lambda']),'full_inner_mse':float(best.inner_mse)})
        print('Intensity bootstrap finished:',field,flush=True)
    rep=pd.concat(allrep,ignore_index=True)
    # Every displayed conditional mean with no positive data for that call type is suppressed.
    rep['conditional_not_identified']=rep.calltype_positive_n.eq(0)
    rep.loc[rep.conditional_not_identified,'mean_positive']=np.nan
    rep.to_csv(out/'representative_predictions.csv',index=False)
    rep[rep.model.eq('selected_full')].to_csv(out/'selected_representative.csv',index=False)
    pd.concat(fulltuning).to_csv(out/'full_tuning.csv',index=False)
    (out/'coefficients.json').write_text(json.dumps(coefs,ensure_ascii=False,indent=2),encoding='utf-8')
    if bootstrap:np.savez_compressed(out/'bootstrap_predictions.npz',resampled_expids=np.asarray(samples),**boot_export)
    pd.DataFrame(OPT_LOG).to_csv(out/'optimizer_log.csv',index=False)
    summary={'full_selections':selection_summary,'bootstrap_replicates':bootstrap,'bootstrap_unit':'whole expID; same resamples for every field; structure/lambda fixed',
        'oof_diff_bootstrap':5000,'oof_diff_scope':'fixed OOF predictions, paired expID percentile intervals; no retraining uncertainty or multiplicity adjustment',
        'legacy_scope':'Frozen historical full-data configuration, refit each outer train fold. Diagnostic conditional comparator, not unbiased evaluation of the historical model-selection pipeline.',
        'fields':FIELDS,'primary_fields':PRIMARY,'outer_folds':5,'inner_folds':3,'seed':SEED,
        'n_pairs':d.expID.nunique(),'n_rows':len(d),'oof_rows':len(oof),'representative_selected_rows':int(rep.model.eq('selected_full').sum()),
        'optimizer_fits':len(OPT_LOG),'optimizer_failures':sum(not x['success'] for x in OPT_LOG),'elapsed_seconds':time.perf_counter()-start,
        'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    write_methods(out,summary,scores,comparisons)
    validate_outputs(out)
    return summary

def validate_outputs(out):
    """Independent arithmetic and membership checks of the saved outputs."""
    out=Path(out);d=prepare();oof=pd.read_csv(out/'oof_predictions.csv')
    sc=pd.read_csv(out/'scores.csv');sel=pd.read_csv(out/'outer_selections.csv')
    tuning=pd.read_csv(out/'inner_tuning.csv');rep=pd.read_csv(out/'selected_representative.csv')
    counts=[]
    def check(name,condition):
        counts.append({'check':name,'passed':bool(condition)})
        assert condition,name
    expected={int(d.iloc[i].csv_line):f for f,(_,te) in enumerate(splits(d)) for i in te}
    check('saved_folds_match_shared_protocol',all(int(f)==expected[int(i)] for i,f in zip(oof.csv_line,oof.fold)))
    check('pairs_one_fold',oof.groupby('expID').fold.nunique().eq(1).all())
    check('unique_rows',not oof.duplicated(['field','model','csv_line']).any())
    check('complete_278_per_candidate',oof.groupby(['field','model']).size().eq(278).all())
    check('probabilities_valid',oof.p_positive.between(0,1).all())
    check('conditional_values_nonnegative',oof.mean_positive.ge(0).all())
    check('hurdle_product',np.allclose(oof.mean_all,oof.p_positive*oof.mean_positive))
    for row in sc.itertuples():
        s=oof[oof.field.eq(row.field)&oof.model.eq(row.model)]
        if row.population=='positive':s=s[s.observed>0]
        e=s['mean_all' if row.population=='all' else 'mean_positive']-s.observed
        check(row.field+':'+row.model+':'+row.population+':rmse',np.isclose(np.sqrt(np.mean(e**2)),row.rmse))
        check(row.field+':'+row.model+':'+row.population+':mae',np.isclose(abs(e).mean(),row.mae))
    for _,r in sel.iterrows():
        s=tuning[tuning.field.eq(r.field)&tuning.outer_fold.eq(r.outer_fold)].sort_values(['inner_mse','model','lambda'])
        best=s.iloc[0]
        check(r.field+':'+str(r.outer_fold)+':inner_selection',best.model==r.model and best['lambda']==r['lambda'])
        p=oof[oof.field.eq(r.field)&oof.fold.eq(r.outer_fold)].pivot(index='csv_line',columns='model',values='mean_all')
        check(r.field+':'+str(r.outer_fold)+':selected_oof',np.allclose(p.selected_inner,p[r.model]))
    check('representative_216_rows',len(rep)==216 and not rep.duplicated(['field','Context','CallType','Distance']).any())
    check('all_zero_call_conditional_suppressed',rep.loc[rep.calltype_positive_n.eq(0),'mean_positive'].isna().all())
    if (out/'bootstrap_predictions.npz').exists():
        b=np.load(out/'bootstrap_predictions.npz')
        rng=np.random.default_rng(SEED+92);ids=np.sort(d.expID.unique())
        check('bootstrap_resampling_reproducible',np.array_equal(b['resampled_expids'],np.stack([rng.choice(ids,len(ids),replace=True) for _ in b['resampled_expids']])))
        for field in FIELDS:
            s=rep[rep.field.eq(field)];arr=b[field]
            check(field+':bootstrap_hurdle_product',np.allclose(arr[:,:,2],arr[:,:,0]*arr[:,:,1]))
            for j,col in enumerate(['p_positive','mean_positive','mean_all']):
                lo,hi=np.quantile(arr[:,:,j],[.025,.975],axis=0);valid=s[col+'_low'].notna().to_numpy()
                check(field+':'+col+':bootstrap_quantiles',np.allclose(s.loc[valid,col+'_low'],lo[valid]) and np.allclose(s.loc[valid,col+'_high'],hi[valid]))
    result={'passed':True,'n_checks':len(counts),'n_failed':0,'checks':counts}
    (out/'validation.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    return result

def write_methods(out,summary,scores,diffs):
    text='''# 响应强度补充实验：是否胜过简单均值

本轮使用Data02全部278播放/139实验对。主发声为播放后出现叫声；所有回归含log(1+播放前叫声数)。主测量为VocalNcalls、HeadsUpDuration、ApproachDuration；净增数VocalRelNCalls及两项截余窗时长为补充。Duration_capped=min(Duration,60-Latency)，未发生为0；该敏感性不声称恢复了完整真实行为时长。

## 同折比较

外层5折expID完整留出，与supplement/shared_outer_folds.csv完全相同；内层3折seed=20261143。
训练总体均值与训练声型均值分别提供发生率、正值条件均值及总体均值。某声型训练中没有正值时，条件预测借用训练集正值总体均值以完成评分，发生率仍为0；此为明确的池化回退，不能说该声型已识别条件强度。代表表只要整个声型没有该行为，条件均值均留空并标conditional_not_identified。

新两部分模型用logistic发生部；正次数减一后用Poisson准似然估计均值1+exp(xβ)，不是声称正次数服从零截断Poisson分布。正时长/60用fractional-logit。协变量基准为情境、声型、Distance/100、log(N/8)、log(1+基线叫声)。callslopes再加入三自然声各自的Distance/100与log(N/8)偏离斜率。两部分共享候选惩罚0.1/1/10，截距惩罚0.01。每个候选在内层按全部播放总体MSE选罚；selected_inner进一步在两个均值基线与两种结构之间按内层MSE选择。阳性RMSE/MAE是外层另外报告的条件性能，没有用测试阳性误差反向调参。

legacy_fixed是旧模型的明确冻结配置对照：时间发生部冻结为抬头/发声有早期声型项、接近无该项、λ=1；正次数分别冻结ZTP和ZTNB、时长沿旧fractional模型。每外折均只用训练数据重拟合发生和强度参数，绝不导入全数据概率或系数。旧配置历史上见过同一数据，故仅为条件于既有设定的诊断基线，不称旧完整选模流程的无偏成绩。净增数原来没有强度模型，所以不虚构其legacy对照。

## 评分与区间

全部播放评分用预测无条件均值q×m+对照真实0或正值；阳性记录评分只在Y>0的测试记录上用m+，每项均报告原单位RMSE与MAE。不同测量的秒与次不合并成一个总分。5000次整对bootstrap同时重抽所有模型固定OOF记录，差值为候选减基准，负值较好；区间不含重训练/再选模、音轨或新海浪录音不确定性，多候选比较为未校正探索性结果。

最终全数据仍只通过内层分数选择模型与惩罚。36代表条件固定8只和播放前0声，按情境、声型、50/100/150米分别报告，支持计数含基线0和8只精确匹配列。200次整对重拟合固定已选结构与惩罚，每个draw同时算发生概率、条件均值与无条件均值，后者有自己的区间，不借用条件区间。所有六测量共用同一组draw，bootstrap_predictions.npz可复算。

输出scores.csv和paired_differences.csv回答是否比简单均值更有用；selected_representative.csv给出216行（其中3主测量108行，另108为净增和时长编码敏感性）。新模型的成绩和推荐不能仅凭拟合收敛或验收项数判定。
'''
    text+='\n## 本次选择\n\n'+pd.DataFrame(summary['full_selections']).to_markdown(index=False)+'\n'
    text+='\n## 主测量全部播放折外误差\n\n'+scores[scores.field.isin(PRIMARY)&scores.population.eq('all')].to_markdown(index=False)+'\n'
    text+='\n## 主测量相对声型均值的RMSE差\n\n'+diffs[diffs.field.isin(PRIMARY)&diffs.population.eq('all')&diffs.reference.eq('stimulus_mean')&diffs.metric.eq('rmse')].to_markdown(index=False)+'\n'
    (out/'methods.md').write_text(text,encoding='utf-8')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--bootstrap',type=int,default=200);p.add_argument('--out');a=p.parse_args()
    run(a.out,a.bootstrap)
