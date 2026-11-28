"""Build the supplementary decision report and matched-score figures."""
from pathlib import Path
import json
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .supplement_common import OUT,REPO
from .report import md

CN={'commuting':'赶路','searching':'寻找食物','after':'进食后','control':'海浪','flat':'平直型','mod':'调制型','tv':'双声型'}
JN={'additive_pair':'原主效应','natural_context_pair':'自然声×情境','call_slopes_pair':'声型×距离/规模','context_slopes_pair':'两组交互并存','additive_triple':'原结构＋三阶行为','natural_context_triple':'情境交互＋三阶行为','selected_inner':'训练内自动选择'}
EN={'heads':'抬头','vocal':'发声','approach':'接近','any':'任意行为','three_primary_average':'三主端点等权平均'}
FN={'VocalNcalls':'总叫声数','HeadsUpDuration':'抬头记录时长','ApproachDuration':'接近记录时长'}

def save(fig,name):
    folder=OUT/'figures';folder.mkdir(exist_ok=True)
    fig.canvas.draw()
    skill=Path(os.environ.get('NATURE_FIGURE_SCRIPTS', Path.home()/'.codex/skills/nature-figure/scripts'))
    if skill.exists():
        sys.path.insert(0,str(skill))
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(fig,json_out=folder/f'{name}.alignment.json',strict=True)
    else:
        sizes=np.array([[a.get_position().width,a.get_position().height] for a in fig.axes])
        assert np.ptp(sizes[:,0])*fig.get_figwidth()*72<1.5 and np.ptp(sizes[:,1])*fig.get_figheight()*72<1.5
    fig.savefig(folder/f'{name}.pdf',facecolor='white')
    fig.savefig(folder/f'{name}.svg',facecolor='white')
    fig.savefig(folder/f'{name}.png',dpi=300,facecolor='white')
    plt.close(fig)

def figures(jc,ic,tc):
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'font.size':9,
       'axes.unicode_minus':False,'svg.fonttype':'none','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    # Figure contract: each plot asks whether extra structure beats its matched baseline.
    models=list(JN)[1:]
    fig,axs=plt.subplots(1,3,figsize=(11,4.2),sharey=True)
    fig.subplots_adjust(left=.20,right=.98,top=.84,bottom=.25,wspace=.18)
    for k,(ax,pop,title) in enumerate(zip(axs,['all','natural','control'],['全部播放','自然声侧','海浪对照侧'])):
        s=jc[(jc.validation=='pair')&(jc.population==pop)&(jc.metric=='nll')].set_index('model').loc[models]
        ax.axvline(0,color='#999999',lw=.8)
        for i,r in enumerate(s.itertuples()):
            ax.plot([r.low,r.high],[i,i],color='#3979A8',lw=1.2);ax.scatter(r.difference,i,s=24,color='#3979A8')
        ax.set_yticks(range(len(models)),[JN[m] for m in models]);ax.set_ylim(len(models)-.5,-.5)
        ax.set_xlim(-.04,.15);ax.set_xticks([-.04,0,.05,.10,.15]);ax.set_title(f'{chr(97+k)}  {title}',loc='left')
        ax.set_xlabel('联合对数损失差')
    fig.text(.20,.10,'参照：原主效应两两模型；负值为改善。线为5000次整对重抽样95%区间（固定折外预测）。',fontsize=8)
    fig.text(.20,.035,'自然声×情境的总体小幅改善主要来自对照；复杂选择流程未改善自然声侧预测。',fontsize=8)
    save(fig,'joint_structure_validation')
    fig,axs=plt.subplots(1,3,figsize=(11,4.0),sharey=True)
    fig.subplots_adjust(left=.17,right=.98,top=.84,bottom=.27,wspace=.25)
    for k,(ax,field) in enumerate(zip(axs,FN)):
        names=['hurdle_shared','hurdle_callslopes','legacy_fixed_ztnb' if field=='VocalNcalls' else 'legacy_fixed_duration','selected_inner']
        s=ic[(ic.field==field)&(ic.population=='all')&(ic.reference=='stimulus_mean')&(ic.metric=='rmse')].set_index('model').loc[names]
        ax.axvline(0,color='#999999',lw=.8)
        for i,r in enumerate(s.itertuples()):
            ax.plot([r.low,r.high],[i,i],color='#50836B',lw=1.2);ax.scatter(r.difference,i,s=24,color='#50836B')
        ax.set_yticks(range(4),['新共享模型','新声型交互','原固定配置','训练内自动选择']);ax.set_ylim(3.5,-.5)
        ax.set_title(f'{chr(97+k)}  {FN[field]}',loc='left')
        ax.set_xlabel('RMSE差（次）' if field=='VocalNcalls' else 'RMSE差（秒）')
        lim=(-.6,.6) if field=='VocalNcalls' else (-1.7,2.3);ax.set_xlim(*lim)
    fig.text(.17,.11,'参照：训练声型均值；总体预测含无事件播放。负值为改善，线为整对95%区间。',fontsize=8)
    fig.text(.17,.045,'原配置是历史固定设定的诊断性重拟合；不能用它替代完整选模流程的验证成绩。',fontsize=8)
    save(fig,'intensity_baseline_validation')
    fig,ax=plt.subplots(figsize=(8.5,4.5));fig.subplots_adjust(left=.27,right=.97,top=.85,bottom=.22)
    eps=['heads','vocal','approach','any','three_primary_average']
    for j,(model,label,col) in enumerate([('two_part','两部分法','#3979A8'),('selected','跨方法训练内选择','#C87736')]):
        s=tc[(tc.model==model)&(tc.metric=='brier4')&(tc.reference=='discrete_selected')].set_index('endpoint').loc[eps]
        for i,r in enumerate(s.itertuples()):
            y=i+(j-.5)*.18;ax.plot([r.low,r.high],[y,y],color=col,lw=1.1);ax.scatter(r.difference,y,s=24,color=col,label=label if i==0 else None)
    ax.axvline(0,color='#999999',lw=.8);ax.set_yticks(range(5),[EN[e] for e in eps]);ax.set_ylim(4.6,-.6)
    ax.set_xlabel('3、10、30、60秒平均Brier之差');ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,1.23),ncol=2)
    fig.text(.27,.08,'参照：同折、训练内调参的离散时间法；负值为改善。线为整对95%区间。',fontsize=8)
    save(fig,'time_family_validation')

def consistent_table():
    r=pd.read_csv(OUT/'time/representative.csv')
    r=r[((r.model=='two_part')&(r.endpoint!='any'))|((r.model=='two_part_union_projected')&(r.endpoint=='any'))].copy()
    r['reporting_scope']='probability-consistent alternative; predictive superiority not established'
    r.to_csv(OUT/'probability_consistent_time_table.csv',index=False,encoding='utf-8-sig')
    rows=[]
    for context in ['commuting','searching','after']:
        for dist in [50,100,150]:
            for call in ['control','flat','mod','tv']:
                s=r[(r.Context==context)&(r.Distance==dist)&(r.CallType==call)].set_index('endpoint')
                cells=[f'{100*s.loc[e,"p60"]:.1f}% / {s.loc[e,"rmst60_s"]:.1f}' for e in ['heads','vocal','approach','any']]
                a=s.loc['any'];n=int(a.observed_at_distance_n)
                count='无样本' if n==0 else '/'.join(str(int(s.loc[e,'observed_at_distance_events'])) for e in ['heads','vocal','approach','any'])+f'，n={n}'
                flags=[]
                if a.distance_extrapolation:flags.append('距离外推')
                if a.group_extrapolation:flags.append('群体外推')
                flags.append('精确条件n='+str(int(a.exact_N8_baseline0_n)))
                rows.append([CN[context],dist,CN[call],*cells,count,'；'.join(flags)])
    text='''# 与原八组合概率一致的时间表（补充方案）

固定8只、播放前叫声0。每格为60秒发生概率 / RMST60秒。三单行为采用两部分法，任意行为使用其CDF的并集界投影。所有60秒概率严格等于原八组合模型边际，投影只可能改变窗内曲线及等待时间。未证明其预测精度优于离散法；这是为统一图、表和Q4概率而提供的透明替代方案。原模型完整保留。

实测计数仅匹配声型、情境、距离，按抬头/声/近/任意顺序；精确条件n另匹配8只和基线0。完整144项区间、中位时间及支持在同名CSV中。区间200次整对重拟合，不含新音轨或重新选模不确定性。

'''+md(['情境','米','声音','抬头','发声','接近','任意','实测计数','支持'],rows)
    (OUT/'probability_consistent_time_table.md').write_text(text,encoding='utf-8')
    return r

def run():
    js=pd.read_csv(OUT/'joint/scores.csv');jc=pd.read_csv(OUT/'joint/comparisons.csv')
    ins=pd.read_csv(OUT/'intensity/scores.csv');ic=pd.read_csv(OUT/'intensity/paired_differences.csv')
    ts=pd.read_csv(OUT/'time/scores.csv');tc=pd.read_csv(OUT/'time/paired_score_differences.csv')
    jrows=[]
    for model in JN:
        a=js[(js.model==model)&(js.population=='all')].set_index('validation')
        b=js[(js.model==model)&(js.population=='natural')&(js.validation=='pair')].iloc[0]
        diff='参照'
        if model!='additive_pair':
            c=jc[(jc.model==model)&(jc.validation=='pair')&(jc.population=='all')&(jc.metric=='nll')].iloc[0]
            diff=f'{c.difference:+.4f} [{c.low:+.4f}, {c.high:+.4f}]'
        jrows.append([JN[model],f'{a.loc["pair","nll"]:.4f}',f'{a.loc["track","nll"]:.4f}',f'{b.nll:.4f}',diff])
    itrows=[]
    for field in FN:
        a=ins[(ins.field==field)&(ins.population=='all')].set_index('model')
        legacy='legacy_fixed_ztnb' if field=='VocalNcalls' else 'legacy_fixed_duration'
        c=ic[(ic.field==field)&(ic.population=='all')&(ic.model=='selected_inner')&(ic.reference=='stimulus_mean')&(ic.metric=='rmse')].iloc[0]
        itrows.append([FN[field],*[f'{a.loc[m,"rmse"]:.3f}' for m in ['stimulus_mean',legacy,'hurdle_shared','hurdle_callslopes','selected_inner']],f'{c.difference:+.3f} [{c.low:+.3f}, {c.high:+.3f}]'])
    trows=[]
    for ep in ['heads','vocal','approach','three_primary_average','any']:
        a=ts[ts.endpoint==ep].set_index('model');c=tc[(tc.endpoint==ep)&(tc.model=='two_part')&(tc.metric=='brier4')].iloc[0]
        trows.append([EN[ep],*[f'{a.loc[m,"brier4"]:.6f}' for m in ['discrete_selected','two_part','selected']],f'{c.difference:+.6f} [{c.low:+.6f}, {c.high:+.6f}]'])
    figures(jc,ic,tc);consistent_table()
    summary=json.loads((OUT/'joint/summary.json').read_text(encoding='utf-8'))
    report='''# 第3问补充实验：哪些改动确实值得采用

本轮已实跑，数值全部来自指定Data02。它补足原版关于强度基准、交互结构及时间路线的检验；涉及这些比较的判断以本文件为准。原代码、主图、Q4表和结果完整保留，哈希保护与独立复算见results/q3/supplement/validation.json。

## 更新后的判断

**联合行为继续以原两两主效应模型为主。** 自然声×情境略有改善，但区间跨零且自然声侧未改善；声型特异距离/规模斜率及三阶行为项没有稳定收益。新增候选的全数据训练内冠军不等于已经获得外部泛化优势，因此补充目录的Q4表仅为结构敏感性，正式Q4仍读取原表。

**接近持续时长应降为描述和声型均值基准。** 新旧回归路线的折外误差都不及简单声型均值，不能再把细分距离、情境的条件时长写成可靠预测。抬头固定共享路线显示探索性改善；叫声次数改善仍不确定。发生概率、阳性强度、无条件期望分别报告。

**时间路线没有明确精度胜者，新增概率一致版表。** 两部分法与离散法的主评分差区间跨零，不能声称两部分更准，也不能把“不显著”当作正式等效性证明。两部分法的P60严格与原联合模型一致，因此提供它作为图、表、Q4统一概率的补充展示方案；原离散结果用于方法敏感性。任意行为的中间时刻仍作明确的概率界投影，不声称拟合了完整联合时间过程。

## 1. 联合概率：交互带来的变化很大，但准确性收益不清楚

所有候选均用主发声“播放后叫过”，调整基线叫声。外层整对5折、内层3折；结构和惩罚仅用训练记录选择。音轨验证也把自然轨道及其全部配对海浪一起留出。表中NLL越小越好，差值区间固定折外预测，按实验对重抽5000次。

'''+md(['结构/流程','整对NLL','音轨NLL','整对验证自然声侧NLL','相对原模型差 [95%区间]'],jrows)+'''
情境交互整体改善−0.00650，但自然声侧变化为+0.00102；改善主要来自对照，不能说更善于识别自然声下的行为。六种结构在训练内自动选取的完整流程为1.1308，反而高于原路线的1.1066。按音轨留出也未显示选择流程优势。三阶项不是因为形式更丰富就值得保留。

![联合结构检验](results/q3/supplement/figures/joint_structure_validation.png)

模型结构对具体预测仍很重要：固定搜索情境、100米、8只、基线0，仅加入自然声×情境，flat/mod/tv任意行为概率由61.72/57.45/65.84%变为74.55/70.22/77.70%，海浪由15.00%变为10.28%。这足以产生与参考论文和原实现之间差距同量级的变化，但不能将原差距唯一归因于交互，也未证明较高预测更接近真实。两套结果应作为结构不确定性并列，而非选择更符合预期的一套。

固定情境交互结构后，主/净增发声定义的单格最大差为3.34个百分点；允许重新选模后为12.93个百分点。后者同时包含事件改变和模型选择改变，不能全部归为4条事件差异。相应固定结构与重新选择结果分别保存。

## 2. 强度：必须比简单均值更有用

基线全部来自外层训练集，绝不使用测试记录的声型均值。新两部分模型采用发生logistic与阳性均值模型，按训练内总体MSE选惩罚；同时检验声型距离/规模斜率。所有列都在同一278条测试记录上评分。下表为总体RMSE，次数单位为次，时长单位为秒。

'''+md(['结局','声型均值','原固定配置','新共享','新声型交互','训练内选模','选模−声型均值 [95%区间]'],itrows)+'''
“原固定配置”在每个外层训练集重新拟合，未使用全样本系数；但配置历史上已由这批数据选过，仅是条件于既有设置的诊断对照，不能替代原选模流程的无偏成绩。

固定新共享路线的抬头时长较声型均值降低约0.698秒，区间[−1.363,−0.049]秒；完整选模流程的改善区间则跨零，两者不能混用。接近总体选模RMSE增加0.809秒，区间[0.129,1.685]；阳性接近记录中增加2.033秒，区间[0.127,4.475]。即便仅讨论已经接近的群体，细化回归也没有胜过简单声型均值。仅23条阳性记录下，不宜强调精确条件时长。

![强度与均值基准比较](results/q3/supplement/figures/intensity_baseline_validation.png)

MAE、阳性子集RMSE、训练总体均值对照，以及净增叫声、两项截剩余观察窗时长敏感性全部保留。时长截窗后数值改变较大尤其接近，但未改变声型均值应作为重要基准的判断。时长只能称“记录时长”，不能恢复未知真实完整时长。海浪没有接近阳性，其阳性条件时长不输出可解释估计。

## 3. 时间：公平比较后，结构一致性比小数点优势更值得关注

同事件、同139对分折，比较按秒离散风险与P60×条件截断log(T+0.5)正态时间分布。两部分发生部来自主事件的两两联合模型；其惩罚在各训练集内部选择，每个时间内折也不使用持出记录调发生部参数。正时延协变量与离散模型相同，发生部使用联合模型的log距离，因此比较两套完整流程，不把差值全归因于分布族。

主指标固定3、10、30、60秒四点Brier。另给61个整秒点Brier、60秒及0秒Brier、同一ceil秒质量下的NLL。抬头/任意的0秒原子单独保留，正时延只拟合严格正的事件；未发生者进入发生部，不删除。下表差值为两部分减离散。

'''+md(['端点','离散法内选','两部分法','跨方法内选','两部分−离散 [95%区间]'],trows)+'''
三主端点平均差−0.000275，区间[−0.003151,0.002422]，目前没有可靠精度优胜证据。新增候选并没有复现“参考论文数字更低所以方法必更好”的表面判断；参考0.107与本轮的0.109来自不同事件、协变量和分折，不能跨实验直接排名。

![同口径时间比较](results/q3/supplement/figures/time_family_validation.png)

两部分的36代表条件、四端点P60都与原主联合模型边际完全一致，解决了原独立时间预测与联合概率最多10.31个百分点的差异。这是结构保证，不能当作准确率提升。任意行为窗内CDF仍有包含关系冲突，投影至[max单项CDF,min(1,单项CDF之和)]并独立评价；投影在60秒不改联合边际。单项时间分布和联合时间依赖仍有模型不确定性。

新版[概率一致的36条件时间表](results/q3/supplement/probability_consistent_time_table.md)及[144项区间数据](results/q3/supplement/probability_consistent_time_table.csv)同时提供P60、RMST60、窗内中位时间、零事件/无样本与距离/规模外推。RMST包含60秒未响应群体。时间预测区间200次同抽样整对重拟合，保留所有行为之间的抽样配对；区间固定模型选择，不包含新音轨和新海浪录音。

## 4. 验证、出处和复现

本轮的主要效应区间均是固定折外预测的实验对bootstrap；音轨检验另按自然音轨簇抽样。它们不包含重新选模波动，候选比较是探索性的且未作多重检验校正。末端小幅跨零或刚过零，都不应包装成新模型全面优胜。独立检查包括原文件哈希保护、分折、逐行真实事件、评分复算、系数还原概率、概率归一、CDF单调、秒级质量以及bootstrap分位数。

参考第5/6版论文提供了均值基准、情境交互和两部分时间路线的比较动机；本轮事件定义、候选、统一分折及所有新数字均为本队实跑。二元联合模型和固定窗时间分析的文献出处沿用原review_q3.md及evidence_notes.md。本轮没有将参考论文的实验数字当作本队结果。

完整运行：

```powershell
python -m q3.supplement --joint-bootstrap 300 --bootstrap 200
```

只重建汇总：`python -m q3.supplement --summarize-only`。入口与细节见q3/supplement_README.md；各子目录的methods.md、summary.json、OOF CSV、系数及重抽样NPZ均交付。

**实际采用状态：** 原联合模型与正式Q4入口保留；情境交互表用于结构敏感性。时间新增概率一致版本，离散结果并列保留，未声称正式等效或预测优胜。接近强度以实测描述和声型均值为主，回归条件预测降为探索性；抬头和叫声强度的有限收益按验证结果陈述。
'''
    (REPO/'review_q3_supplement.md').write_text(report,encoding='utf-8')
    rec={'joint_primary':'../q4_conditional_probabilities.csv','joint_replacement':False,
        'joint_sensitivity':'joint/q4_conditional_probabilities.csv','time_consistent_alternative':'probability_consistent_time_table.csv',
        'time_superiority_established':False,'approach_duration_recommendation':'Use observed description and stimulus-mean baseline; covariate-specific regression remains exploratory.',
        'comparison_scope':'Matched event definitions and outer pairs; exploratory conditional fixed-OOF score intervals.'}
    (OUT/'recommendations.json').write_text(json.dumps(rec,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'figure_contract.md').write_text('三幅补充图分别回答交互、强度和时间复杂化是否优于同折基准；全部图用实际折外差值及5000次整对区间，未隐藏不显著或负面结果。Python绘图，PDF/SVG/300dpi PNG；主图三个平行面板，默认8–9pt，导出前对齐检查，导出后PDF字号与碰撞另验。各图只比较同一评分和相同分母，强度各面板明确原单位。',encoding='utf-8')
    print('Supplementary manuscript, tables, and figures generated.',flush=True)

if __name__=='__main__':run()
