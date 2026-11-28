"""Same-endpoint, same-fold tests of Q3 covariate and response interactions.

Writes only results/q3/supplement/joint; preserves the original Q3 outputs.
Run from repository: python -m q3.supplement_joint --bootstrap 300
"""
from pathlib import Path
import argparse
import hashlib
import json
import time
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp

from .supplement_common import data, splits, SEED, LAMBDAS, OUT
from .joint import STATES, PAIRS, CALLS, CONTEXTS, FEATURES, design as base_design
from .joint import Joint, grid, support, add_probs

MODELS=['additive_pair','natural_context_pair','call_slopes_pair',
        'context_slopes_pair','additive_triple','natural_context_triple']
OPTIMIZER_RETRIES=[]

def design(d,model):
    x=base_design(d); names=list(FEATURES)
    if model in ['natural_context_pair','context_slopes_pair','natural_context_triple']:
        call=d.CallType.ne('control').to_numpy(float)
        x=np.column_stack([x,call*d.Context.eq('searching'),call*d.Context.eq('after')])
        names+=['natural_x_searching','natural_x_after']
    if model in ['call_slopes_pair','context_slopes_pair']:
        call=np.column_stack([d.CallType.eq(k).to_numpy(float) for k in CALLS[1:]])
        x=np.column_stack([x,call*np.log(d.Distance.to_numpy()/50)[:,None],call*np.log(d.Npenguins.to_numpy()/8)[:,None]])
        names += [f'{k}_x_log_distance' for k in CALLS[1:]]+[f'{k}_x_log_size' for k in CALLS[1:]]
    return x,names

class InteractionJoint:
    def __init__(self,model='additive_pair',lam=1.):
        self.model=model; self.lam=float(lam)
        self.interactions=np.column_stack([PAIRS,STATES.prod(axis=1)]) if model.endswith('triple') else PAIRS

    def fit(self,d,y,weights=None):
        x,self.feature_names=design(d,self.model);n,k=x.shape;q=self.interactions.shape[1]
        y=np.asarray(y,int); w=np.ones(n) if weights is None else np.asarray(weights,float)
        penalty=np.r_[np.tile(np.r_[.05,np.ones(k-1)][:,None],(1,3)).ravel(),np.ones(q)]
        def objective(theta):
            logits=x@theta[:-q].reshape(k,3)@STATES.T+self.interactions@theta[-q:]
            lp=logits-logsumexp(logits,axis=1)[:,None]
            r=np.exp(lp);r[np.arange(n),y]-=1;r*=w[:,None]
            gradient=np.r_[(x.T@(r@STATES)).ravel(),(r@self.interactions).sum(axis=0)]
            return -np.dot(w,lp[np.arange(n),y])+.5*self.lam*np.dot(penalty,theta**2),gradient+self.lam*penalty*theta
        result=minimize(objective,np.zeros(len(penalty)),jac=True,method='L-BFGS-B',options={'maxiter':1200,'ftol':1e-10,'gtol':1e-6})
        if not result.success:
            OPTIMIZER_RETRIES.append({'model':self.model,'lambda':self.lam,'message':str(result.message)})
            result=minimize(objective,result.x,jac=True,method='L-BFGS-B',options={'maxiter':4000,'ftol':1e-11,'gtol':1e-6})
        if not result.success: raise RuntimeError(f'{self.model}: {result.message}')
        self.theta=result.x;self.k=k;self.q=q;self.iterations=int(result.nit)
        self.gradient_max=float(abs(result.jac).max());return self

    def predict(self,d):
        x,_=design(d,self.model)
        logits=x@self.theta[:-self.q].reshape(self.k,3)@STATES.T+self.interactions@self.theta[-self.q:]
        p=np.exp(logits-logsumexp(logits,axis=1)[:,None])
        assert (p>=0).all() and np.allclose(p.sum(axis=1),1,atol=1e-12)
        return p

    def serialize(self):
        return {'model':self.model,'lambda':self.lam,'features':self.feature_names,
                'interaction_terms':['HV','HA','VA']+(['HVA'] if self.q==4 else []),
                'theta':self.theta.tolist(),'n_parameters':len(self.theta),
                'gradient_max':self.gradient_max,'iterations':self.iterations}

def losses(y,p):
    return -np.log(np.maximum(p[np.arange(len(y)),y],1e-15)),np.sum((p-np.eye(8)[y])**2,axis=1)

def tune(d,y,n=3,group='expID'):
    rows=[];folds=list(splits(d,n,group,inner=True))
    for model in MODELS:
        for lam in LAMBDAS:
            prediction=np.zeros((len(d),8))
            for tr,te in folds:
                prediction[te]=InteractionJoint(model,lam).fit(d.iloc[tr],y[tr]).predict(d.iloc[te])
            nll,brier=losses(y,prediction)
            rows.append({'model':model,'lambda':lam,'nll':float(nll.mean()),'brier8':float(brier.mean())})
    return pd.DataFrame(rows).sort_values(['nll','model','lambda']).reset_index(drop=True)

def fixed_oof_intervals(frame,validation,group,draws=5000):
    rows=[]
    for population in ['all','natural','control']:
        sub=frame if population=='all' else frame[frame.Type.eq('call' if population=='natural' else 'control')]
        ids=np.sort(sub[group].unique());rng=np.random.default_rng(SEED+81)
        weights=rng.multinomial(len(ids),np.repeat(1/len(ids),len(ids)),size=draws)
        for metric in ['nll','brier8']:
            wide=sub.pivot(index=['csv_line','expID','pair_track'],columns='model',values=metric).reset_index()
            for model in [*MODELS,'selected_inner']:
                if model=='additive_pair':continue
                delta=wide[model]-wide['additive_pair']
                agg=pd.DataFrame({'group':wide[group],'delta':delta}).groupby('group').delta.agg(['sum','count']).reindex(ids)
                simulated=(weights@agg['sum'].to_numpy())/(weights@agg['count'].to_numpy())
                rows.append({'validation':validation,'population':population,'metric':metric,'model':model,
                    'reference':'additive_pair','difference':float(delta.mean()),
                    'low':float(np.quantile(simulated,.025)),'high':float(np.quantile(simulated,.975)),
                    'bootstrap_unit':group,'replicates':draws,'scope':'fixed out-of-fold predictions; not refit intervals'})
    return pd.DataFrame(rows)

def validate(d,y,out,group='expID',validation='pair'):
    predictions={m:np.zeros((len(d),8)) for m in [*MODELS,'selected_inner']}
    fold_id=np.full(len(d),-1); selected=[];tunings=[];inner_rows=[];fold_rows=[]
    for fold,(tr,te) in enumerate(splits(d,5,group)):
        train=d.iloc[tr].reset_index(drop=True); target=y[tr];tuning=tune(train,target,3,group)
        best=tuning.iloc[0];tuning['outer_fold']=fold;tunings.append(tuning)
        for inner,(_,vv) in enumerate(splits(train,3,group,inner=True)):
            for i in vv:inner_rows.append({'outer_fold':fold,'inner_fold':inner,'csv_line':int(train.iloc[i].csv_line),'expID':int(train.iloc[i].expID),'pair_track':train.iloc[i].pair_track})
        for model in MODELS:
            row=tuning[tuning.model.eq(model)].iloc[0]
            fit=InteractionJoint(model,row['lambda']).fit(train,target)
            predictions[model][te]=fit.predict(d.iloc[te])
            selected.append({'outer_fold':fold,'candidate':model,'lambda':float(row['lambda']),
                'inner_nll':float(row.nll),'chosen_by_inner':model==best.model})
        predictions['selected_inner'][te]=predictions[best.model][te];fold_id[te]=fold
        for i in te:fold_rows.append({'csv_line':int(d.iloc[i].csv_line),'expID':int(d.iloc[i].expID),'pair_track':d.iloc[i].pair_track,'fold':fold})
        print(f'supplement joint {validation}: fold {fold+1}/5',flush=True)
    pd.DataFrame(fold_rows).to_csv(out/f'{validation}_folds.csv',index=False)
    pd.DataFrame(inner_rows).to_csv(out/f'{validation}_inner_folds.csv',index=False)
    pd.concat(tunings).to_csv(out/f'{validation}_tuning.csv',index=False)
    pd.DataFrame(selected).to_csv(out/f'{validation}_choices.csv',index=False)
    records=[];scores=[];calibration=[];eight=[]
    for model,p in predictions.items():
        nll,brier=losses(y,p)
        frame=d[['csv_line','expID','pair_track','CallType','Context','Type']].copy()
        frame['model']=model;frame['fold']=fold_id;frame['state']=y;frame['nll']=nll;frame['brier8']=brier
        for k in range(8):frame[f'p_{k:03b}']=p[:,k]
        records.append(frame)
        for population,mask in [('all',np.ones(len(d),bool)),('natural',d.Type.eq('call').to_numpy()),('control',d.Type.eq('control').to_numpy())]:
            scores.append({'validation':validation,'model':model,'population':population,'n':int(mask.sum()),'nll':float(nll[mask].mean()),'brier8':float(brier[mask].mean())})
            for k in range(8):eight.append({'validation':validation,'model':model,'population':population,'state':f'{k:03b}','observed':int((y[mask]==k).sum()),'predicted':float(p[mask,k].sum())})
        for endpoint,mask in [('heads',STATES[:,0]),('vocal',STATES[:,1]),('approach',STATES[:,2]),('any',np.arange(8)>0)]:
            probability=p@mask;observed=np.asarray(mask)[y]
            for category in range(5):
                bins=pd.qcut(pd.Series(probability).rank(method='first'),5,labels=False).eq(category).to_numpy()
                calibration.append({'validation':validation,'model':model,'endpoint':endpoint,'bin':category,'n':int(bins.sum()),'predicted':float(probability[bins].mean()),'observed':float(observed[bins].mean()),'binary_brier':float(np.mean((probability[bins]-observed[bins])**2))})
    frame=pd.concat(records,ignore_index=True);frame.to_csv(out/f'{validation}_oof.csv',index=False)
    pd.DataFrame(calibration).to_csv(out/f'{validation}_calibration.csv',index=False)
    pd.DataFrame(eight).to_csv(out/f'{validation}_eight_counts.csv',index=False)
    return pd.DataFrame(scores),fixed_oof_intervals(frame,validation,group)

def predict_result(d,g,y,fit):
    p=fit.predict(g); result=pd.concat([add_probs(g,p),support(d,g,y)],axis=1)
    result['vocal_definition']='post_calls_gt_0';result['approach_definition']='flag'
    result['model']=fit.model;result['lambda']=fit.lam;result['source']='model_adjusted_prediction'
    result['baseline_condition']='VocalNcallsBefore=0';return result

def run(out=None,bootstrap=300):
    start=time.perf_counter();out=Path(out) if out else OUT/'joint';out.mkdir(parents=True,exist_ok=True)
    d=data();y=d.state_main.to_numpy(int);g=grid(range(5,201,5));reps=g.Distance.isin([50,100,150]).to_numpy()
    # Same mathematical implementation as the historical baseline at fixed lambda.
    baseline_checks=[]
    for lam in LAMBDAS:
        old=Joint('bernoulli',lam).fit(d,y).predict(g)
        new=InteractionJoint('additive_pair',lam).fit(d,y).predict(g)
        difference=float(abs(old-new).max());assert difference<1e-9
        baseline_checks.append({'lambda':lam,'max_probability_difference':difference})
    all_scores=[];all_comparisons=[]
    for label,group in [('pair','expID'),('track','pair_track')]:
        score,compare=validate(d,y,out,group,label);all_scores.append(score);all_comparisons.append(compare)
    scores=pd.concat(all_scores);comparisons=pd.concat(all_comparisons)
    scores.to_csv(out/'scores.csv',index=False);comparisons.to_csv(out/'comparisons.csv',index=False)
    tuning=tune(d,y,5);tuning.to_csv(out/'full_tuning.csv',index=False);best=tuning.iloc[0]
    fit=InteractionJoint(best.model,best['lambda']).fit(d,y)
    result=predict_result(d,g,y,fit);pred=fit.predict(g)
    candidates=[];coefficients=[]
    for candidate in MODELS:
        c=tuning[tuning.model.eq(candidate)].iloc[0];m=InteractionJoint(candidate,c['lambda']).fit(d,y)
        r=predict_result(d,g[reps].reset_index(drop=True),y,m);candidates.append(r);coefficients.append(m.serialize())
    pd.concat(candidates).to_csv(out/'candidate_representative.csv',index=False)
    (out/'candidate_models.json').write_text(json.dumps(coefficients,indent=2),encoding='utf-8')
    rng=np.random.default_rng(SEED+208);all_draws={};boot_meta=[]
    for scheme,group in [('pair','expID'),('track','pair_track')]:
        ids=np.sort(d[group].unique());draws=[]
        for b in range(bootstrap):
            sampled=pd.Series(rng.choice(ids,len(ids),replace=True)).value_counts()
            weights=d[group].map(sampled).fillna(0).to_numpy()
            mb=InteractionJoint(best.model,best['lambda']).fit(d,y,weights)
            draws.append(mb.predict(g))
            if (b+1)%100==0:print(f'supplement joint {scheme} bootstrap {b+1}/{bootstrap}',flush=True)
        draws=np.asarray(draws);all_draws[scheme]=draws
        for k in range(8):
            result[f'p_{k:03b}_{scheme}_lo']=np.quantile(draws[:,:,k],.025,axis=0)
            result[f'p_{k:03b}_{scheme}_hi']=np.quantile(draws[:,:,k],.975,axis=0)
        for endpoint,mask in [('heads',STATES[:,0]),('vocal',STATES[:,1]),('approach',STATES[:,2]),('any',np.arange(8)>0)]:
            marg=draws@mask;result[f'p_{endpoint}_{scheme}_lo']=np.quantile(marg,.025,axis=0);result[f'p_{endpoint}_{scheme}_hi']=np.quantile(marg,.975,axis=0)
        boot_meta.append({'scheme':scheme,'unit':group,'clusters':len(ids),'replicates':bootstrap})
    result.to_csv(out/'q4_conditional_probabilities.csv',index=False,encoding='utf-8-sig')
    result[reps].to_csv(out/'joint_representative.csv',index=False,encoding='utf-8-sig')
    np.savez_compressed(out/'bootstrap_representative_probabilities.npz',pair=all_draws['pair'][:,reps],track=all_draws['track'][:,reps],grid=result[reps][['Distance']].to_numpy())
    contrasts=[]
    for i,r in result[reps & g.CallType.ne('control')].iterrows():
        j=g.index[g.Context.eq(r.Context)&g.Distance.eq(r.Distance)&g.CallType.eq('control')][0]
        for k in range(8):
            row={'Context':r.Context,'CallType':r.CallType,'Distance':r.Distance,'state':f'{k:03b}',
                'p_call':pred[i,k],'p_control':pred[j,k],'delta_pp':100*(pred[i,k]-pred[j,k]),
                'distance_extrapolation':bool(r.distance_extrapolation),'group_extrapolation':bool(r.group_extrapolation)}
            for scheme,draws in all_draws.items():
                delta=100*(draws[:,i,k]-draws[:,j,k]);row[scheme+'_lo']=np.quantile(delta,.025);row[scheme+'_hi']=np.quantile(delta,.975)
            contrasts.append(row)
    pd.DataFrame(contrasts).to_csv(out/'joint_contrasts.csv',index=False)
    sensitivity=[]
    for definition,yy in [('original_vocal',d.state_original.to_numpy(int)),('approach_time',d.state_time.to_numpy(int))]:
        tune_alt=tune(d,yy,5);tune_alt.to_csv(out/f'{definition}_full_tuning.csv',index=False)
        a=tune_alt.iloc[0];mm=InteractionJoint(a.model,a['lambda']).fit(d,yy)
        r=predict_result(d,g,yy,mm);r['vocal_definition']='post_gt_pre' if definition=='original_vocal' else 'post_calls_gt_0'
        r['approach_definition']='latency_present' if definition=='approach_time' else 'flag'
        r.to_csv(out/f'{definition}_probabilities.csv',index=False)
        sensitivity.append({'definition':definition,'selection_scope':'reselected_structure_and_penalty','model':a.model,'lambda':float(a['lambda']),
            'max_abs_state_probability_change_rep':float(abs(mm.predict(g)[reps]-pred[reps]).max()),
            'max_abs_any_probability_change_rep':float(abs(mm.predict(g)[reps,0]-pred[reps,0]).max())})
        fixed=InteractionJoint(best.model,best['lambda']).fit(d,yy)
        fixed_result=predict_result(d,g[reps].reset_index(drop=True),yy,fixed)
        fixed_result['vocal_definition']='post_gt_pre' if definition=='original_vocal' else 'post_calls_gt_0'
        fixed_result['approach_definition']='latency_present' if definition=='approach_time' else 'flag'
        fixed_result['selection_scope']='fixed_structure_and_penalty'
        fixed_result.to_csv(out/f'{definition}_fixed_structure_representative.csv',index=False)
        fixed_prediction=fixed.predict(g)[reps]
        sensitivity.append({'definition':definition,'selection_scope':'fixed_structure_and_penalty','model':best.model,'lambda':float(best['lambda']),
            'max_abs_state_probability_change_rep':float(abs(fixed_prediction-pred[reps]).max()),
            'max_abs_any_probability_change_rep':float(abs(fixed_prediction[:,0]-pred[reps,0]).max())})
    (out/'selected_model.json').write_text(json.dumps(fit.serialize(),indent=2),encoding='utf-8')
    c=comparisons[(comparisons.validation=='pair')&(comparisons.population=='all')&(comparisons.model=='selected_inner')&(comparisons.metric=='nll')].iloc[0]
    summary={'selected_full_model':best.model,'selected_lambda':float(best['lambda']),
        'full_cv_nll':float(best.nll),'baseline_exact_reproduction':baseline_checks,
        'selected_procedure_vs_additive_pair_nll':c.to_dict(),
        'selected_procedure_oof':scores[scores.model.eq('selected_inner')].to_dict('records'),
        'optimizer_retries':OPTIMIZER_RETRIES,'optimizer_unresolved_failures':0,
        'bootstrap':boot_meta,'sensitivity':sensitivity,'n_rows':len(d),'n_pairs':d.expID.nunique(),
        'representative_conditions':int(reps.sum()),'q4_rows':len(result),
        'seed':SEED,'elapsed_seconds':time.perf_counter()-start,
        'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'recommendation_scope':'Supplementary candidate, not automatic replacement of original Q4 table. Compare nested selected pipeline and per-candidate paired intervals; differences exploratory, no multiplicity correction.',
        'uncertainty_scope':'Prediction percentile intervals fix selected structure and penalty. Pair bootstrap clusters expID; track bootstrap resamples natural track labels with complete paired controls. Both conditional on single sea-wave recording, not unknown individual identities or all day dependence.'}
    (out/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    write_methods(out,summary,scores,comparisons)
    print(json.dumps({'selected':best.model,'lambda':float(best['lambda']),'elapsed':summary['elapsed_seconds'],'selected_vs_additive':c.to_dict()},ensure_ascii=False),flush=True)
    return summary

def write_methods(out,summary,scores,comparisons):
    descriptions={'additive_pair':'原两两行为关联＋协变量主效应','natural_context_pair':'增加自然声/对照×两个非基准情境','call_slopes_pair':'增加三类自然声各自的对数距离及规模斜率','context_slopes_pair':'前两组协变量交互并存','additive_triple':'主效应协变量＋三阶HVA行为关联','natural_context_triple':'自然声×情境＋三阶HVA行为关联'}
    text='''# 第3问联合概率交互补充实验

本轮与原分析使用相同Data02、同主事件（播放后叫过并调整基线）和8状态，未拿参考论文不同定义下的1.094作性能基准。三阶关联是HVA的状态依赖，不是声型×情境协变量交互，两种复杂度分别检验。

## 候选与统一验证

'''
    text+='\n'.join(f'- `{k}`：{v}。' for k,v in descriptions.items())
    text+='''

基础协变量为截距、情境、声型、log(距离/50)、log(群体/8)、log(1+播放前叫声数)。截距惩罚权重0.05，其余主效应及所有交互为1；总负对数似然加λ/2倍加权参数平方，λ候选0.1、1、10。新增交互统一使用基准尺度；不因看到测试成绩改缩放。

外5折、内3折按supplement_common分组；每个候选内选λ，selected_inner再按训练内分数选择候选。全数据5折仅用于最终拟合选择。每个音轨验证折同时带上完整实验对和配对对照，内层同样按音轨分组。冻结折外损失差的区间按配对或音轨簇5000次重抽样；自然声侧和对照侧单列，防止容易预测的对照掩盖自然声误差。

基础additive_pair在三个固定λ下与原q3.joint.Joint的全数据预测精确一致。其新外折成绩可能与历史成绩略有差别，因为本轮全部候选统一使用新协议的内层随机种子；这不是实现变更。

## 实跑评分

'''
    text+=scores.to_markdown(index=False,floatfmt='.5f')
    text+='\n\n## 与原结构的配对差\n\n'
    subset=comparisons[(comparisons.validation=='pair')&(comparisons.population=='all')&(comparisons.metric=='nll')]
    text+=subset[['model','difference','low','high']].to_markdown(index=False,floatfmt='.5f')
    text+=f'\n\n全数据训练内选择为 **{summary["selected_full_model"]}，λ={summary["selected_lambda"]}**。选中最终候选不意味着其改善已获确定性支持；应首先查看selected_inner的折外成绩及配对差区间。所有候选比较为探索性，没有多重比较校正。\n'
    text+='''
## 预测与限制

joint_representative.csv保留36条件、q4_conditional_probabilities.csv保留480条件，与旧输出字段兼容，但独立存于supplement/joint，不自动覆盖原表。baseline=0、N=8；距离或群体外推、有试验零事件和无精确条件样本沿用原审计标记。bootstrap固定选中结构与λ，分别300实验对和300自然音轨簇重拟合；每簇带上成对海浪。单一海浪录音不可能提供海浪录音之间方差，也未识别未知重复企鹅个体。

新模型的original_vocal_probabilities.csv与approach_time_probabilities.csv分别重调参、重拟合，保留原净增发声和信接近计时敏感性；这包含定义变化引发重新选模的变化，不是定义的固定模型净效应。另交付*_fixed_structure_representative.csv，固定主事件选出的结构和λ，只改变事件定义重新估计参数；summary.json按selection_scope明确区分两类。曲线条件变化可由交互支持，但因非随机距离、规模及少量阳性，不能据此断言声型的特异生态功能。依赖同一份数据反复比较带来选择不确定性；本文保留全部候选和负结果。
'''
    (out/'methods.md').write_text(text,encoding='utf-8')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--bootstrap',type=int,default=300);p.add_argument('--out');args=p.parse_args()
    run(args.out,args.bootstrap)
