"""Generate the Chinese results manuscript and complete human-readable tables."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

CN={'commuting':'赶路','searching':'寻找食物','after':'进食后','control':'海浪','flat':'平直型','mod':'调制型','tv':'双声型',
    'heads':'首次抬头','vocal':'首次发声','approach':'首次接近','any':'首次任意行为†'}
KEY=['Context','CallType','Distance']

def md(headers,rows):
    return '| '+' | '.join(headers)+' |\n|'+ '|'.join(['---']*len(headers))+'|\n'+'\n'.join('| '+' | '.join(str(x) for x in r)+' |' for r in rows)+'\n'

def run(root,out):
    root=Path(root); out=Path(out)
    d=pd.read_csv(out/'derived_events.csv'); t=pd.read_csv(out/'time_representative.csv')
    proj=pd.read_csv(out/'time_any_projection_exploratory.csv')
    effective=t.copy()
    for _,r in proj.iterrows():
        mask=(effective.Context==r.Context)&(effective.CallType==r.CallType)&(effective.Distance==r.Distance)&(effective.endpoint=='any')
        for col in ['p60','p60_low','p60_high','rmst60_s','rmst60_low','rmst60_high','median_s']:
            effective.loc[mask,col]=r[col]
        effective.loc[mask,'model']='union_probability_projection_exploratory'
        effective.loc[mask,'median_status']='not_reached_by_60s' if pd.isna(r.median_s) else 'reached'
    effective.to_csv(out/'time_representative_display.csv',index=False,encoding='utf-8-sig')
    rows=[]; details=[]
    for c in ['commuting','searching','after']:
        for dist in [50,100,150]:
            for call in ['control','flat','mod','tv']:
                s=effective[(effective.Context==c)&(effective.CallType==call)&(effective.Distance==dist)].set_index('endpoint')
                cells=[f'{100*s.loc[e,"p60"]:.1f}% / {s.loc[e,"rmst60_s"]:.1f}' for e in ['heads','vocal','approach','any']]
                r=s.loc['any']; n=int(r.observed_at_distance_n)
                obs='无该距离样本' if n==0 else '/'.join(str(int(s.loc[e,'observed_at_distance_events'])) for e in ['heads','vocal','approach','any'])+f'（n={n}）'
                flags=[]
                if r.distance_extrapolation: flags.append('距离外推')
                if r.group_extrapolation: flags.append('群体外推')
                if not n: flags.append('无该点试验')
                if n and any(s.observed_at_distance_events.eq(0)): flags.append('含实测零事件')
                flags.append('精确8只基线0 n='+str(int(r.exact_N8_baseline0_n)))
                rows.append([CN[c],dist,CN[call],*cells,obs,'；'.join(flags)])
                for ep in ['heads','vocal','approach','any']:
                    a=s.loc[ep]
                    details.append([CN[c],dist,CN[call],CN[ep],f'{a.p60*100:.1f} [{a.p60_low*100:.1f}, {a.p60_high*100:.1f}]',
                        f'{a.rmst60_s:.1f} [{a.rmst60_low:.1f}, {a.rmst60_high:.1f}]',
                        '60秒内未达到' if pd.isna(a.median_s) else f'{a.median_s:.0f}',
                        '无样本' if not n else f'{int(a.observed_at_distance_events)}/{n}', '；'.join(flags)])
    table=md(['情境','米','播放声','首次抬头','首次发声','首次接近','首次任意†','实测H/V/A/任意','支持说明'],rows)
    pre='''# 8只企鹅的60秒回应概率与受限平均等待时间

单元格为 **60秒内发生概率 / 60秒受限平均等待时间（秒）**。统一播放前叫声数=0。等待时间包含60秒未回应的群体，不能解读为“回应者要等多少秒”。实测H/V/A/任意列只匹配情境、声型和距离，混合真实群体规模及基线；精确8只且基线0的样本量另列。0/n是试验中零事件；无样本不是零响应。单项为删失时间模型；任意†为四端点CDF逻辑投影后的补充估计，只保证事件包含边界，不是完整联合生存模型。它与前三项均有同一实验对bootstrap的95%区间，见区间详表。Q4统一使用另交付的八组合联合概率。

'''
    (out/'representative_table.md').write_text(pre+table,encoding='utf-8')
    (out/'representative_table_intervals.md').write_text(pre+md(['情境','米','声型','端点','概率% [95%区间]','RMST秒 [95%区间]','中位秒','实测事件/n','支持'],details),encoding='utf-8')
    j=pd.read_csv(out/'joint_representative.csv'); con=pd.read_csv(out/'joint_contrasts.csv',dtype={'state':str})
    example=con[(con.Context=='commuting')&(con.Distance==100)]
    exrows=[]
    for call in ['flat','mod','tv']:
        rr=[CN[call]]
        for state in ['000','010','100','110','111']:
            r=example[(example.CallType==call)&(example.state==state)].iloc[0]
            rr.append(f'{r.delta_pp:+.1f} [{r.track_lo:+.1f}, {r.track_hi:+.1f}]')
        exrows.append(rr)
    exampletab=md(['叫声','无行为000','仅发声010','仅抬头100','抬头＋发声110','三种都有111'],exrows)
    pair=pd.read_csv(out/'paired_comparisons.csv'); pair=pair[(pair.stratum=='all')&(pair.endpoint.isin(['response_main','response_original']))]
    pairtab=md(['口径','都回应','仅自然声','仅海浪','均无','差值及95%整对区间（百分点）'],[
        ['播放后叫过' if r.endpoint=='response_main' else '比播放前多叫',r.both,r.only_natural,r.only_control,r.neither,
         f'{100*r.paired_difference:.2f} [{100*r.pair_bootstrap_ci_low:.2f}, {100*r.pair_bootstrap_ci_high:.2f}]'] for r in pair.itertuples()])
    scores=pd.concat([pd.read_csv(out/'joint_pair_scores.csv'),pd.read_csv(out/'joint_track_scores.csv')])
    scoretab=md(['验证分组','模型/流程','联合对数损失↓','八格Brier↓'],[
        [r.validation,r.family,f'{r.log_loss:.4f}',f'{r.brier8:.4f}'] for r in scores.itertuples()])
    counts=pd.read_csv(out/'joint_pair_eight_counts.csv',dtype={'state':str}); counts=counts[counts.family=='selected']
    counttab=md(['HVA状态','实测次数','折外预测次数'],[[r.state,r.observed,f'{r.oof_expected:.2f}'] for r in counts.itertuples()])
    tv=pd.read_csv(out/'time_validation.csv'); summary=tv.groupby(['endpoint','model']).apply(lambda s:pd.Series({'NLL':np.average(s.nll,weights=s.n_test),'IBS':np.average(s.integrated_brier,weights=s.n_test),'Brier60':np.average(s.brier60,weights=s.n_test)}),include_groups=False).reset_index()
    timetab=md(['时间端点','模型/流程','折外NLL↓','0–60秒Brier↓','60秒Brier↓'],[
        [CN[r.endpoint].replace('†','（未投影）') if r.endpoint=='any' else CN[r.endpoint],r.model,f'{r.NLL:.4f}',f'{r.IBS:.4f}',f'{r.Brier60:.4f}'] for r in summary.itertuples()])
    obs=pd.read_csv(out/'intensity_observed.csv'); allobs=obs[(obs.Context=='all')&(obs.CallType=='all')]
    intensitytab=md(['测量','有正值次数','全部播放均值','有正值时均值','有正值时中位数','60秒编码次数'],[
        [r.variable,r.n_positive,f'{r.mean_all:.2f}',f'{r.mean_positive:.2f}',f'{r.median_positive:.2f}',r.n_at_60] for r in allobs.itertuples()])
    merge=t.merge(j,on=['Context','CallType','Distance','Npenguins','VocalNcallsBefore']); diff=merge.apply(lambda r:abs(r.p60-r['p_'+r.endpoint]),axis=1)
    worst=merge.loc[diff.idxmax()]
    sens=pd.read_csv(out/'time_approach_sensitivity.csv')
    model=json.loads((out/'joint_model.json').read_text(encoding='utf-8'))
    configs=json.loads((out/'time_model_selection.json').read_text(encoding='utf-8'))
    projection_validation=json.loads((out/'time_any_projection_validation.json').read_text(encoding='utf-8'))
    consistency=pd.read_csv(out/'time_endpoint_consistency.csv')
    orig_max=model['sensitivity'][0]['max_abs_representative_probability_change']*100
    apr_max=model['sensitivity'][1]['max_abs_representative_probability_change']*100
    report=f'''# 第3问：海上叫声如何改变企鹅群的回应组合与等待时间

本页保留联合模型的详细验证和原独立离散时间结果。[当前论文主展示](q3/README.md)采用与八格概率相接的共享条件时间曲线。

## 行为结论

在这139组配对回放中，自然叫声后出现至少一种可见行为的比例为 **91/139（65.47%）**，海浪对照为 **20/139（14.39%）**。同群体配对差为 **51.08个百分点**，20,000次整对重抽样95%区间为42.45–59.71个百分点。这个未经协变量调整的比较说明自然声与更多可见回应相伴，但90对播放距离不同，不能直接当成严格同距离效果。[本次实测：paired_comparisons.csv]

固定相同情境、距离、8只群体及播放前叫声数0后，联合模型在100米代表条件下给出的主要变化是：**无行为的概率减少，增量主要落在“只发声”和“抬头并发声”，并非主要落在“只抬头”或“只接近”。** 更近距离的部分调制型条件下，“三种都有”的增量也较突出，不能把100米的分解概括为所有距离一致。以赶路、100米为例，三种叫声相对海浪的概率变化如下，单位均为百分点，方括号为自然音轨整簇重抽样95%区间：

{exampletab}

该比较符合“叫声与维持联系有关”的行为解释。接近事件仅23次，均在自然声下，支持继续研究招募作用，但不足以给每种声型和情境作确定的功能排名。双声型与调制型某些含接近组合的点估计较高，并不等于已证明它们比其他叫声更擅长招募。没有行动仍可能已经听见；概率差也不是同一群体从某状态转到另一状态的可识别路径。[本队解释；方法边界见evidence_notes.md]

![相同条件下八组合概率变化](results/q3/figures/joint_probability_shift_100m.png)

**图1. 自然声相对海浪对照的八组合概率差。** 位顺序为抬头、发声、接近。图中三情境均固定100米、8只及基线叫声0；点为两两关联伯努利模型预测差，线为300次自然音轨整簇重抽样的95%百分位区间，固定已选模型与惩罚。28个自然音轨簇各自带上完整实验对；区间仍以唯一海浪录音为条件。寻找食物×调制型实测仅1–4只，图中8只是群体规模外推。50与150米同版补图见results/q3/figures，150米进食后调制型另为距离外推。八格全部保留，未观测的001也没有擅自设成生物学结构零。

## 8只群体在50、100、150米的回应与等待

表1同时给出三种情境下的四类播放声，包含海浪对照。每格依次为**60秒内发生概率 / 60秒受限平均等待时间（秒）**。后者定义为 E[min(T,60)]，把未回应群体的60秒等待计入，越接近60越常等不到。它不是“仅回应者的平均延迟”，也不是把删失记录当作已在60秒响应。

**任意行为†为补充结果**：先拟合首次有效抬头、发声、接近的最早时刻，再把其CDF投影至单项CDF给定的并集概率上下界。投影公开记录、对每次相同整对bootstrap同时实施，保证表中任意行为概率不低于任一单项；只保证边际事件包含逻辑，不识别完整联合时间分布。原始未约束预测保留在time_representative.csv，显示用表在time_representative_display.csv。各单项未作该投影。

{table}

表中实测H/V/A/任意是同情境、声型和**该距离**的事件计数，未限定8只或基线0。0/n明确表示有试验却零事件；“无该距离样本”表示没有直接观察，两者不能混淆。仅三种代表条件有同时匹配距离、8只和基线0的记录，其余预测由其他条件的信息共同估计。寻找食物×调制型的8只预测全部超实测群体范围；进食后×调制型150米超出30–120米距离支持。即使处于单变量范围内，也不保证联合条件支持充分。[本次实测：support_representative.csv]

完整144项95%区间、窗内中位时间与观测支持列在[区间详表](results/q3/representative_table_intervals.md)。中位时间缺失统一写为“60秒内未达到”，没有给稀少接近格子编造确定等待时间。时间区间来自200次expID整对重抽样，固定结构和惩罚，不涵盖重复音轨、新对照录音及重新选模的不确定性。

## 发生后有多强

叫声次数与记录时长单独回答，不能与首次启动时间混成同一响应变量。下面是全部278次播放的描述；有正值时的均值只针对已经出现该行为的记录。

{intensitytab}

正叫声次数的零截断负二项折外平均负对数似然为2.2709，零截断Poisson为2.6496，因此用前者估计发生后的次数。代表条件的正次数均值、整对区间和包含不发声时的期望次数均在intensity_representative.csv；无条件均值是时间模型发声概率乘以正次数均值，其区间没有冒用条件均值区间。

时长是群体第一只开始至最后一只停止的跨度，不能解释为每只企鹅平均持续时间。原研究文字说限于60秒窗，但3条抬头、7条接近出现启动时间加持续时长大于60秒，且时长均记为60。我们保留原值，另将时长截为 min(记录时长,60−启动时间) 后重拟合，作为编码敏感性。记录时长的fractional-logit预测只是有事件时的探索性强度，不恢复完整未截断持续时间。海浪组没有接近阳性，条件接近时长不可识别，报告格留空；审计列保留纯模型借力值。[原研究表1/Code1；本队敏感性；本次intensity_duration_conflicts.csv]

## 这些结论有多大把握

### 联合概率的整对与音轨验证

两条候选均使用所有278条记录和全部八状态。外层5折按expID整对留出，内层3折在训练对中同时挑模型结构与惩罚。另按自然音轨整簇留出，音轨所属实验对的海浪记录也一起留出；该测试仍条件于唯一海浪录音。无协变量基线只用训练集的平滑八格频率。

{scoretab}

`selected`评估内层选择流程，避免拿全数据挑好的赢家回头声称无偏。伯努利路线在各外折均被选中；最终全数据5折调参选择λ=1。Brier和对数损失均改善，按音轨留出未使优势消失。不过，校准图显示的只是跨条件总体校准，不能证明每个稀疏格子准确。折外八格计数如下，尤其001观测为0却预测约2.93，提示收缩模型并非完全复制经验零值：

{counttab}

![折外校准](results/q3/figures/joint_oof_calibration.png)

图2按折外预测分为五个等频组，展示预测概率与观测比例。曲线不是训练拟合优度，也不是正式的校准假设检验；局部样本量不足及同轨道相关性仍保留。

### 等待时间的独立验证与一致性

Cox/Efron调整模型已实际运行。抬头68次事件只有8种不同记录时刻，其中9条为0秒；接近的海浪组零事件使Cox出现分离，系数绝对值约24.84且标准误非有限。故本队转用收缩离散风险，保留0秒原子，正时间按秒向上取整；该计时离散化对单个真实时间引入至多1秒误差，模型误差另计。Cox残差与时间的相关性仅为诊断筛查，未当作经过整对校准的正式比例风险检验。

{timetab}

时间结构与惩罚同样在每个外层训练集内部挑选；selected_inner是完整流程成绩。各端点本身事件频率不同，不能跨端点按NLL大小选“最好的一种行为”。有无早期声型效应的损失差很小，不能宣传为显著优胜。任意行为逻辑投影另用匹配的四端点折外CDF计算，折外NLL为{projection_validation['nll']:.4f}，0–60秒Brier为{projection_validation['integrated_brier']:.4f}，60秒Brier为{projection_validation['brier60']:.4f}，见time_any_projection_validation.json。该验证没有用测试结局决定投影规则，也没有拿原始任意模型成绩代替后处理成绩。

原始独立时间模型在{int(consistency.coherence_violation_60.sum())}/36个代表条件的60秒概率上违反任意事件包含关系；逐时间最大投影调整为{consistency.max_abs_projection_pp.max():.2f}个百分点。投影公式为 F任意*=min(min(1,ΣF单项),max(max F单项,F任意原始))，不改动单项曲线，并对相同抽样的四条bootstrap曲线逐次实施，再计算区间与RMST。它是本队基于概率恒等约束的透明后处理，不能证明三行为的真实联合时间依赖已被识别。

![原始累计发生曲线](results/q3/figures/survival_observed_cumulative.png)

图3给出含60秒删失的原始累计发生曲线与300次整对重抽样区间，混合实际情境、距离和群体规模，作为调整预测的观测参照，不能代替表1的固定条件预测。仅回应者的抬头、发声、接近、任意事件中位数分别为2、3.2、8、2秒；包含所有播放后，对应原始RMST60为45.86、43.17、55.87、37.45秒。快速响应者的中位数与总体受限平均等待时间回答的是不同问题。

时间与联合模型独立拟合、距离形式及收缩强度不同，因此同一端点的60秒概率不必相同。当前代表条件最大差约{100*diff.max():.1f}个百分点，发生在{CN[worst.Context]}、{CN[worst.CallType]}、{int(worst.Distance)}米的{CN[worst.endpoint]}；该格也是群体规模外推。这是实质性的模型不确定性，不能只挑较大的概率。第4问统一读取联合分布，时间模型用于等待时间及其配套概率，不交叉替换两套表的列。

### 事件定义与编码敏感性

{pairtab}

主发声事件定义为 VocalNcalls>0，85条事件全部有首声时间；原VocalYesNo逐行等于播放后次数大于播放前次数，共81条。两口径有4条差异。联合模型两套主要预测的单格最大绝对变化为{orig_max:.2f}个百分点；主线结论未因这一定义改变，但净增启动时刻没有逐声数据支持，不能借用首声时间。

接近标志有23条阳性，首接近时间有28条，其中5条标志为0且时长也为0。主分析相信标志，敏感性相信计时；联合代表预测单格最大变化为{apr_max:.2f}个百分点。时间敏感性中接近概率最大绝对变化为{100*sens[sens.endpoint=='approach'].delta_p60_vs_flag.abs().max():.2f}个百分点，说明接近预测比总体结论更受编码影响。原始行号、冲突标记和两套派生字段全部保留。[audit_summary.json、joint_model.json、time_approach_sensitivity.csv]

## 模型定义与复现

一次观察为一个企鹅群的一次播放。H、V、A分别表示60秒窗内群体是否出现抬头、播放后叫声、接近，状态编码为4H+2V+A。无行为000包括完整观察却三项皆无的记录；时间上用event=0、time=60表达右删失；0秒真实抬头保留event=1。

两两关联模型为

\\[
P(Y=y\\mid x)=\\frac{{\\exp\\{{\\sum_{{j=1}}^3y_jx^T\\beta_j+\\theta_{{HV}}y_Hy_V+\\theta_{{HA}}y_Hy_A+\\theta_{{VA}}y_Vy_A\\}}}}{{\\sum_{{z\\in\\{{0,1\\}}^3}}\\exp\\{{\\sum_jz_jx^T\\beta_j+\\sum_{{j<k}}\\theta_{{jk}}z_jz_k\\}}}}.
\\]

x包括截距、情境、四种播放声型、log(距离/50)、log(群体数量/8)、log(1+播放前叫声数)。参数通过总负对数似然加岭惩罚估计；λ候选为0.1、1、10，截距惩罚权重0.05，其他参数为1。多项回归以000为参照保留其余7个logit，使用同一输入、λ候选和截距惩罚规则。两路线均不以独立二元概率相乘代替联合建模。

多变量伯努利框架来自Dai等；**本队选择**仅保留两两关联、用岭收缩且只放协变量主效应，不估计声型×情境交互、三阶行为关联或条件变化的行为关联。因此三情境的声型差异主要由共同系数和基线概率映射产生，不能据此证明某声型具有情境特异功能。区间也未显式拟合日期和未知重复个体；自然音轨重抽样是对重复刺激的一项敏感性，而非补足所有层级。

时间模型对每个端点估计分段基线的按秒logistic风险，正时间段为1–2、3–5、6–10、11–20、21–40、41–60秒；抬头和任意行为另设0秒原子。对照无接近时收缩可给出小正概率，应解释为模型借力而非该条件实测过接近。S(t)为未发生概率，RMST60为其0到60秒积分。完整公式、损失函数、Cox诊断与系数分别在time_methods.md、q3/time_intensity.py及相应JSON。

复现命令（在仓库根目录）：

```powershell
python -m q3.run --joint-bootstrap 300 --time-bootstrap 200
python -m q3.validate --require-time
```

唯一数值输入为任务指定Data02，SHA-256为 `1480671419ace67d8e94d819c758f2954550a7a40cba92ad43fd9ffa392a61a5`。随机种子20261126；运行环境、依赖和代码哈希见run_manifest.json。验收复算概率和、分折无实验对重叠、系数到概率、两口径和代表表完整性，结果见validation.json。图件已导出PNG/PDF/SVG并进行布局、PDF字号和碰撞检查。

## 给第4问的接口与自评

`results/q3/q4_conditional_probabilities.csv`给出3情境×4声型×5–200米每5米的480行条件分布，固定8只和基线0。八概率均非负且和为1；`p_vocal`是010、011、110、111之和，`p_approach`是001、011、101、111之和。保留声型、距离、情境、事件定义、模型来源、观测支持及两套cluster区间。原发声口径、信接近计时敏感性另表交付。接第2问时只能按共同条件连接，不能按原始行号拼接。

本问已完成原始事件审计、两路线实际拟合、整对与音轨验证、两套发声定义、接近编码敏感性、时间删失分析、强度分离、主图与完整代表表。最稳妥的行为结论是自然叫声相对该海浪录音提高群体可见回应，调整后主要增量含发声。较弱的部分是细分接近时间、未观测状态、群体规模外推以及声型的精细排序。本文保留这些限制，不把小样本模型借力写成直接观察。

## 出处

1. **题面要求**：2026 APMCM Problem C英文题面第3页；指定8只（Data02中位数）、50/100/150米与组合建模。
2. **原研究及测量**：Thiebault等，*Contact and recruit – the importance of acoustic communication in the foraging strategy of a flightless seabird*，[题源论文](https://ore.eu/article/view/1538)，表1、Code1、Supplementary3；[数据存档](https://zenodo.org/records/21376649)。本题所有实测数字重新由指定CSV计算，不引用原研究模型成绩作为本队验证。
3. Dai, B., Ding, S., & Wahba, G. (2013). *Multivariate Bernoulli distribution*. Bernoulli, 19(4), 1465–1483. [DOI](https://doi.org/10.3150/12-BEJSP10)。提供联合分布框架；本队负责小样本限制与选模。
4. Jahn-Eimermacher, A., Lasarzik, I., & Raber, J. (2011). *Statistical analysis of latency outcomes in behavioral experiments*. Behavioural Brain Research, 221(1), 271–275. [DOI](https://doi.org/10.1016/j.bbr.2011.03.007)。支持固定观察窗与删失处理。
5. Terranova, F., et al. (2023). *Penguins perceive variations of source- and filter-related vocal parameters of species-specific vocalisations*. Animal Cognition, 26, 1613–1622. [DOI](https://doi.org/10.1007/s10071-023-01806-w)。同物种圈养个体时间分析先例；并不验证本题海上群体预测。
6. **软件流程致谢**：使用statistical-analysis、paper-lookup及nature-figure技能辅助分析核验和图件检查；相关流程参考Kassis等(2026)，[Scientific Agent Skills](https://arxiv.org/abs/2609.00065)。这些是工作流程来源，不是企鹅行为证据。完整作者与检索可达性记录见evidence_notes.md。
'''
    (root/'review_q3.md').write_text(report,encoding='utf-8')
    # Machine-readable bridge audit: never silently merge independent model probabilities.
    merge['time_minus_joint']=merge.apply(lambda r:r.p60-r['p_'+r.endpoint],axis=1)
    merge[KEY+['endpoint','p60','time_minus_joint']].to_csv(out/'time_vs_joint_probabilities.csv',index=False)
    print('Chinese manuscript and complete representative tables generated.',flush=True)

if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]; run(root,root/'results/q3')
