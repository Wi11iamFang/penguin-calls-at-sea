"""Generate the current Q2 method review and manuscript statement from fused results.

Historical seven-model narrative is retained in q2.legacy_report. This module
does not refit models or modify numerical validation/selection tables.
"""
from pathlib import Path
import argparse
import os
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
NAMES = {'flat':'平直型 flat','modulated':'调制型 mod','twovoice':'双声型 tv'}
MODEL_NAMES = {'M0':'原始均值实际距离连线','M1':'简约指数','M2':'简约幂律',
    'M3':'普通低自由度样条','M4':'单调低自由度样条','M5':'实际距离IR',
    'M6':'中心等序改造','M7':'逐指标S形','IR_LOG':'log₂距离IR',
    'SPLINE_LOG':'log₂单调样条','BLEND':'S形与log₂样条等权混合'}


def md(frame):
    def val(v):
        if pd.isna(v): return '—'
        if isinstance(v, (float, np.floating)): return f'{v:.5f}'
        return str(v).replace('|', r'\|')
    return '| '+' | '.join(map(str,frame.columns))+' |\n| '+' | '.join(['---']*len(frame.columns))+' |\n'+\
        '\n'.join('| '+' | '.join(val(v) for v in row)+' |' for row in frame.itertuples(index=False,name=None))


def radius_label(row, prefix=''):
    status = row[prefix+'status']
    value = row[prefix+'radius_m']
    if status == 'crossing': return f'{value:.1f}'
    if status == 'below_near': return '近端未达标'
    if status == 'right_censored': return f'≥{row.support_max_m:g}'
    return '不支持/失败'


def generate(out, review, statement=None):
    out=Path(out).resolve()
    def read(name): return pd.read_csv(out/f'{name}.csv')
    scores=read('validation_scores'); ranges=read('threshold_ranges')
    stability=read('threshold_stability'); data=read('distance_summary')
    raw_cross=read('raw_first_crossings'); raw_nodes=read('raw_nodes')
    completion=read('completion_bounds'); roworder=read('row_order_diagnostic')
    conditional=read('completion_conditional_bounds'); ranks=read('completion_rank_guarantees')
    node_guarantees=read('observed_node_guarantees')
    playback=read('playback_checks'); local=read('threshold_local_diagnostic')
    retention=read('comparison_retention') if (out/'comparison_retention.csv').is_file() else None
    baseline=ranges[(ranges.scenario=='baseline')&(ranges.weight=='equal')]

    def rr(model,call,rule,t):
        g=baseline[(baseline.model_id==model)&(baseline.call==call)&(baseline.rule==rule)&np.isclose(baseline.threshold,t)]
        if len(g)!=1: raise ValueError(f'Expected one range: {model}/{call}/{rule}/{t}')
        return g.iloc[0]
    def rawr(call,rule,t):
        g=raw_cross[(raw_cross.call==call)&(raw_cross.rule==rule)&np.isclose(raw_cross.threshold,t)]
        if len(g)!=1: raise ValueError('Missing raw crossing')
        return g.iloc[0]
    def score(model,rule,metric='mae'):
        return float(scores[(scores.model_id==model)&(scores.rule==rule)][metric].iloc[0])
    def stable(model,call,rule,t):
        row=stability[(stability.model_id==model)&(stability.call==call)&(stability.rule==rule)&np.isclose(stability.threshold,t)].iloc[0]
        if row.crossings:
            text=f'{row.min_crossing_m:.1f}–{row.max_crossing_m:.1f}'
        else: text='无窗内交点'
        if row.crossings!=row.scenarios:
            text+=f'；交点{int(row.crossings)}/{int(row.scenarios)}，近端失败{int(row.below_near)}，右截尾{int(row.right_censored)}'
        return text

    # All tables below are derived from current output, never copied historical numbers.
    comparison=[]
    for model in [m for m in MODEL_NAMES if m in set(scores.model_id)]:
        comparison.append({'模型':model+' '+MODEL_NAMES[model],
            '单指标MAE（45项）':score(model,'components'),
            '均值MAE（15项）':score(model,'mean'),
            '均值RMSE':score(model,'mean','rmse'),
            '瓶颈MAE（15项）':score(model,'all'),
            '瓶颈RMSE':score(model,'all','rmse')})
    comparison=pd.DataFrame(comparison)
    main=[]; sens=[]; same=[]; support=[]
    for call,label in NAMES.items():
        main.append({'声型':label,
            'S形均值0.50':radius_label(rr('M7',call,'mean',.5)),
            'S形均值0.60':radius_label(rr('M7',call,'mean',.6)),
            'S形均值0.70':radius_label(rr('M7',call,'mean',.7)),
            'M4全部过0.50':radius_label(rr('M4',call,'all',.5)),
            'M4全部过0.60':radius_label(rr('M4',call,'all',.6)),
            'M4全部过0.70':radius_label(rr('M4',call,'all',.7))})
        same.append({'声型':label,
            'S形均值':radius_label(rr('M7',call,'mean',.5)),
            'S形全部':radius_label(rr('M7',call,'all',.5)),
            'M4均值':radius_label(rr('M4',call,'mean',.5)),
            'M4全部':radius_label(rr('M4',call,'all',.5))})
        for model,rule,task in [('M7','mean','S形均值'),('M4','all','M4瓶颈')]:
            sens.append({'声型':label,'任务':task,'0.50七设置跨度':stable(model,call,rule,.5),
                         '0.70七设置跨度':stable(model,call,rule,.7)})
        for t in [.5,.7]:
            raw=rawr(call,'mean',t)
            bracket=(f'{raw.left_passing_node_m:g}–{raw.right_failing_node_m:g}'
                     if raw.status=='crossing' else raw.status)
            support.append({'声型':label,'阈值':f'{t:.2f}','原始首次下穿节点':bracket,
                '原始实际距离连线':radius_label(raw),'S形趋势交点':radius_label(rr('M7',call,'mean',t)),
                'M4趋势交点':radius_label(rr('M4',call,'mean',t)),
                'IR_LOG拟合交点':radius_label(rr('IR_LOG',call,'mean',t))})
    main=pd.DataFrame(main);sens=pd.DataFrame(sens);same=pd.DataFrame(same);support=pd.DataFrame(support)
    mod_high = main['声型']==NAMES['modulated']
    main.loc[mod_high,'M4全部过0.70'] += '†'
    boundrows=[]
    for row in completion[(completion.rule=='mean')&completion.threshold.isin([.5,.7])].itertuples(index=False):
        row=pd.Series(row._asdict())
        boundrows.append({'声型':NAMES[row.call],'阈值':f'{row.threshold:.2f}',
                          'IR_LOG点值':radius_label(row,'point_'),
                          '完成下界':radius_label(row,'lower_'),'完成上界':radius_label(row,'upper_')})
    boundtable=pd.DataFrame(boundrows)
    conditional_rows=[]
    for row in conditional.query("rule=='mean' and delta==0.10 and threshold in [0.50, 0.70]").itertuples(index=False):
        row=pd.Series(row._asdict())
        conditional_rows.append({'声型':NAMES[row.call], '阈值':f'{row.threshold:.2f}',
            'IR_LOG 下界（米）':radius_label(row,'lower_'), 'IR_LOG 上界（米）':radius_label(row,'upper_')})
    conditional_table=pd.DataFrame(conditional_rows)
    tv_mod=ranks.query("case=='bounded_cell_mean' and rule=='mean' and call_a=='modulated' and call_b=='twovoice'")
    def margin(delta,threshold):
        row=tv_mod[np.isclose(tv_mod.delta,delta)&np.isclose(tv_mod.threshold,threshold)].iloc[0]
        return row.b_lower_minus_a_upper_m
    raw_256=node_guarantees.query("rule=='mean' and distance_m==256 and threshold==0.5").set_index('call')
    raw_64=node_guarantees.query("rule=='mean' and distance_m==64 and threshold==0.5").set_index('call')
    near_all=node_guarantees.query("rule=='all' and distance_m==4 and threshold==0.7").set_index('call')
    upper256='、'.join(f'{raw_256.loc[c,"completion_high"]:.3f}' for c in NAMES)
    near4='、'.join(f'{near_all.loc[c,"observed"]:.3f}' for c in NAMES)
    positions=roworder[(roworder.call=='twovoice')&np.isclose(roworder.threshold,.7)].copy()
    positiontable=pd.DataFrame({'行序':positions.partition.map({'original':'原行序','shift_50':'循环移动50行','shared_permutation':'固定种子乱序'}),
        '旧式块分位范围（m）':[f'{a:.2f}–{b:.2f}' for a,b in zip(positions.legacy_clipped_q025_m,positions.legacy_clipped_q975_m)]})
    near=local[local.model_id.isin(['M7','M4'])&(local.rule=='mean')&np.isclose(local.threshold,.7)]
    nlocal=int(near.n_near.iloc[0]); m4local=float(near[near.model_id=='M4'].near_mae.iloc[0]); m7local=float(near[near.model_id=='M7'].near_mae.iloc[0])
    mainmodels=list(scores.model_id.unique())
    failed=int(scores.failures.sum()); invalid=int(scores.outside_legal.sum())
    observed=raw_nodes.pivot(index=['call','distance_m'],columns='metric',values='observed_mean')
    tv=[float(observed.loc[('twovoice',d)].mean()) for d in [8,16,32]]
    pflat=playback[(playback.model_id=='M7')&(playback.rule=='mean')&(playback.call=='flat')].iloc[0]
    pmod=playback[(playback.model_id=='M7')&(playback.rule=='mean')&(playback.call=='modulated')].iloc[0]
    zero=ranges[(ranges.model_id=='M7')&(ranges.scenario=='missing_zero')&(ranges.weight=='equal')&
                (ranges.rule=='mean')&np.isclose(ranges.threshold,.5)].set_index('call')
    orders=read('call_order_sensitivity')
    base_orders=orders[(orders.model_id=='M7')&(orders.scenario=='baseline')&(orders.weight=='equal')&
                       (orders.rule=='mean')&orders.strict_identified]
    order_text=[]
    for order,g in base_orders.groupby('descending_order',sort=False):
        trange=f'{g.threshold.min():.2f}–{g.threshold.max():.2f}' if len(g)>1 else f'{g.threshold.iloc[0]:.2f}'
        order_text.append(trange+'时为'+'＞'.join(NAMES[c].split()[0] for c in order.split('>')))
    weights=ranges[(ranges.model_id=='M7')&(ranges.scenario=='baseline')&(ranges.rule=='mean')&np.isclose(ranges.threshold,.5)]
    tvweight=weights[weights.call=='twovoice']
    budget=out/'narrative_tables';budget.mkdir(exist_ok=True)
    for name,table in [('comparison',comparison),('selected_ranges',main),('same_model_rules',same),
                       ('setting_ranges',sens),('raw_vs_fitted_support',support),('completion_mean_bounds',boundtable),
                       ('completion_conditional_mean_bounds',conditional_table)]:
        table.to_csv(budget/f'{name}.csv',index=False,encoding='utf-8-sig')

    retention_table=None
    if retention is not None:
        rows=[]
        for call,metric,d,t in [('flat','amplitude_spectrum',64,.7),
                               ('modulated','spectrogram',128,.6),
                               ('twovoice','envelope',4,.6)]:
            g=retention[(retention.call==call)&(retention.metric==metric)&
                (retention.distance_m==d)&np.isclose(retention.threshold,t)]
            if len(g)!=1:raise ValueError('Missing or duplicate retention example')
            r=g.iloc[0]
            label={'spectrogram':'谱图','amplitude_spectrum':'幅度谱','envelope':'包络'}[metric]
            rows.append({'声型/表征/距离':f'{NAMES[call]} / {label} / {d} m',
                '相关门槛':f'{t:.2f}','观测均值':f'{r.observed_mean:.4f}',
                '有效比较达标':f'{int(r.passing_comparisons)}/{int(r.valid_comparisons)}',
                '达标份额':f'{100*r.observed_passing_share:.1f}%',
                '计划300位置完成界':f'{100*r.planned_300_passing_lower:.1f}%–{100*r.planned_300_passing_upper:.1f}%'})
        retention_table=pd.DataFrame(rows)
        retention_table.to_csv(budget/'retention_examples.csv',index=False,
            encoding='utf-8-sig',lineterminator='\n')

    def text_for(destination, technical=False):
        destination=Path(destination).resolve()
        def link(label,file):
            return f'[{label}]({Path(os.path.relpath(out/file,destination.parent)).as_posix()})'
        def repo_link(label,file):
            return f'[{label}]({Path(os.path.relpath(REPO/file,destination.parent)).as_posix()})'
        shortlist=comparison[comparison['模型'].str.split().str[0].isin(['M7','M4','M3','IR_LOG','SPLINE_LOG','BLEND'])]
        title='# Q2 融合版传播建模 实跑与复现' if technical else '# 第 2 问　哪种企鹅叫声在远处还能保留原来的特征？'
        body=fr'''{title}

**在本次平静水面实验的有效录音比较中，双声型在远处保留了较好的谱形。** 三项等权平均且阈值取0.50时，S形曲线估计双声型、调制型、平直型的连续达标距离分别为 **{rr('M7','twovoice','mean',.5).radius_m:.1f}、{rr('M7','modulated','mean',.5).radius_m:.1f}、{rr('M7','flat','mean',.5).radius_m:.1f}米**。到256米，即使把缺失格补到允许的最高值，三种声型在这个测点的平均保真度仍都低于0.50。连续距离是给定阈值和曲线的声学估计，企鹅的实际辨别距离仍需听觉实验测量。{link('拟合范围','example_ranges.csv')} · {link('测点缺失界','observed_node_guarantees.csv')}

## 从重复录音比较到两种保真判据

Data03–11覆盖三声型、声谱图、幅度谱和振幅包络三个表征，以及4、8、16、32、64、128、256米七距离；参考录音位于1米。声谱图描述随时间变化的频率结构，幅度谱描述频率成分的强弱分布，包络描述整段声音的强弱起伏。原研究在Brandvlei水坝平静水面上方测量传播，海上回放属于另一实验。[原研究](https://ore.eu/article/view/1538)

每个声型只有三个源叫声，源声与参考/远端录音被重复交叉比较。单元有效相关值为{int(data.n_pairs.min())}–{int(data.n_pairs.max())}条，九表合计{int(data.n_pairs.sum())}个非缺失格、{int(data.missing.sum())}个缺失格；这些不是独立企鹅或独立声样数。我们按声型、表征、距离取非缺失均值，每个距离等权，不用剩余行数冒充独立样本精度权重，也不把跨表同一行视为真实配对。{link('逐距离均值、样本数及缺失','distance_summary.csv')}

令三条指标曲线为f₁(d)、f₂(d)、f₃(d)。平均判据为F_mean(d)=[f₁(d)+f₂(d)+f₃(d)]/3；瓶颈判据为F_all(d)=min[f₁(d),f₂(d),f₃(d)]。后者要求三条汇总曲线各自过线，不是逐录音联合过关概率。等权是本题设计，不代表三个表征独立或企鹅对它们使用相同感知权重。

## 同一距离留出下选择不同用途的曲线

我们依次留出8、16、32、64、128米的一整段距离，同折移去三声型的全部九个汇总值，使用其余六距离预测。每个候选比较45项单指标误差、15项综合均值误差和15项瓶颈误差。4米与256米单列边界诊断，不混进主排名。原七种方法保留，并加入逐指标S形、log₂距离IR、log₂单调样条和固定混合；所有候选保持相同汇总与折，参数只由训练响应估计。

**表1　统一内点验证，误差越小越好**

{md(comparison if technical else shortlist)}

S形曲线为f(d)=a/[1+(d/b)^c]，三项分别拟合后再平均。它在均值任务中同时取得最低MAE和RMSE，为 **{score('M7','mean'):.5f}和{score('M7','mean','rmse'):.5f}**。M4在瓶颈任务中同时取得最低MAE和RMSE，为 **{score('M4','all'):.5f}和{score('M4','all','rmse'):.5f}**。两个任务各用验证最优的曲线。M4采用低自由度三次样条加单调约束。[形状约束依据](https://doi.org/10.1007/s11222-013-9448-7)

本轮{len(mainmodels)}项候选的主评分记录中求解失败计数为{failed}、预测越出[-1,1]计数为{invalid}。但整体误差并不保证交点精确：观测均值距0.70不超过0.10的{nlocal}个留出单元中，M4/S形MAE为{m4local:.5f}/{m7local:.5f}，没有明显差距。这是事后局部诊断，不用于反复调参，也不作显著性检验。现有验证只回答同一批声样在已有距离设计内的插值表现。{link('完整统一表','unified_validation.csv')} · {link('逐项预测','validation_predictions.csv')} · {link('阈值附近检查','threshold_local_diagnostic.csv')}

## 潜在、识别与可靠识别的条件范围

相似度0.50、0.60、0.70分别作为“潜在识别”“识别”“可靠识别”的操作门槛。从最近实测距离4米起连续追踪达标区间，在第一次跌破处停止，后续回升不恢复区间。近端失败报告“4米已不达标”，不填为0米；直到256米仍达标报告“至少256米”；平台恰等于阈值时保留平台区间并取其连续达标右边界。不在4–256米外外推范围。门槛的生物学意义仍需辨别实验校准。[传播与接收者听觉的区分](https://pmc.ncbi.nlm.nih.gov/articles/PMC8857932/)

**表2　选定用途下的三档距离（米）**

{md(main)}

† 调制型4.9米来自M4平滑。三声型4米原始包络均低于0.70，详见后文测点结果。均值和瓶颈是两种聚合规则，三档阈值表示各规则内部的严格程度。表3固定模型比较聚合规则的影响。

**表3　固定模型，只改变判据，阈值均为0.50（米）**

{md(same)}

同样使用S形时，双声型从均值的{rr('M7','twovoice','mean',.5).radius_m:.1f}米缩到全部过线的{rr('M7','twovoice','all',.5).radius_m:.1f}米；固定M4则从{rr('M4','twovoice','mean',.5).radius_m:.1f}米缩到{rr('M4','twovoice','all',.5).radius_m:.1f}米。包络构成主要瓶颈，但在4米处起点也较低，不能把全部差异都解释为更快的传播衰减。M4调制型全部过0.70的约{rr('M4','modulated','all',.7).radius_m:.1f}米尤其脆弱：其4米原始包络均值仅0.67484，平滑后才略高于0.70，不应作为实测可靠识别证据。{link('同模型全部阈值','threshold_ranges.csv')}

## 原始反弹怎样改变严格门槛的答案

双声型在8、16、32米的实测三项均值为 **{tv[0]:.6f}、{tv[1]:.6f}、{tv[2]:.6f}**。16米刚低于0.70，之后回升。未经单调化的实际距离连线首次跌破在 **{rawr('twovoice','mean',.7).radius_m:.1f}米**；S形趋势为 **{rr('M7','twovoice','mean',.7).radius_m:.1f}米**，M4为{rr('M4','twovoice','mean',.7).radius_m:.1f}米，IR_LOG为{rr('IR_LOG','twovoice','mean',.7).radius_m:.1f}米。不能将原始低点未经检验地称为噪声，也不能把原始连线交点称为实测真半径。前者保留观测级早期中断，后者估计带形状假设的总体趋势，两种对象必须并列。

**表4　原始节点支撑与趋势交点分列（米）**

{md(support)}

原始首次下穿节点只描述所测均值相邻关系，不排除测点之间未观测的更早下探。保序后的双声型0.70交点虽落在64–128米，但该区间属于拟合节点括界，不是原始首次下穿的实测支撑。原始反弹保留在数据表与图中。{link('原始首次交点与节点类型','raw_first_crossings.csv')} · {link('全部回升记录','raw_rebounds.csv')}

![图1　S形均值趋势与双声型近距离原始反弹]({Path(os.path.relpath(out/'figures/profiles_rebound.png',destination.parent)).as_posix()})

*图1　原始点、M7和M4分别显示；近距离放大用于检验单调趋势是否掩盖一次下穿。拟合线不是在每个距离都实测到的保真度。*

## 三种不确定性必须分开报告

**第一，分析设置敏感性。**下表是基线、中位数替代均值、分别删去五个内点的七设置最小–最大交点，近端失败及右截尾单列。它不覆盖所有模型，也不是95%置信区间。删4/256米的情景因支持窗改变，另列而不混入此表。

{md(sens)}

阈值、权重、缺失压力与曲线形状另行扫描。对于M7和M4均保留均值/最小值，权重含等权及步长0.25的单纯形格点；不把个别设置的优势改写成普遍声型排名。{link('设置跨度及失败状态','threshold_stability.csv')} · {link('完整敏感性情景','threshold_ranges.csv')} · {link('声型排序变化','call_order_sensitivity.csv')}

这些检查确实会改变判断。M7等权均值的阈值网格中，{'；'.join(order_text)}；再提高门槛会出现近端失败，不能继续当作严格三类排序。只改变指标权重，在包含单指标极端的16个固定设置下，双声型0.50交点从{tvweight.radius_m.min():.1f}到{tvweight.radius_m.max():.1f}米。若将所有缺失相关值填0作为压力情景，S形均值的调制型/双声型0.50距离变为 **{zero.loc['modulated','radius_m']:.1f}/{zero.loc['twovoice','radius_m']:.1f}米**，先后顺序反转；这一情景不代表缺失值真实等于0，也不属于下面的IR_LOG完成界。

![图2　同模型聚合对照与选定任务的阈值范围]({Path(os.path.relpath(out/'figures/model_rule_thresholds.png',destination.parent)).as_posix()})

*图2　四格分别固定M7/M4与均值/全部过线。选定用途为M7均值和M4瓶颈；另两格用于区分模型与规则的影响。带状范围若出现，表示确定性设置敏感性，不是采样置信区间。*

**第二，缺失完成外界。**设某单元有效相关值和为S，缺失格数为M；若每个缺失格存在位于[-1,1]的相关系数，补齐300格后的均值被[(S−M)/300,(S+M)/300]约束。固定等权PAVA、正权log₂距离插值、均值/最小值聚合及达标反演保序，可以传播端点得到IR_LOG的完成外界：

{md(boundtable)}

这些外界适用于固定的 **IR_LOG完成数据管线**。共享录音可能限制极端值能否同时出现。若被剔除的比较无法定义相关性，外界仅供压力测试。新声样的抽样不确定性需要另外估计。{link('两规则全部完成界及边界状态','completion_bounds.csv')}

**任意允许的缺失补齐后，仍能确定几个测点事实。** 4米没有缺失，按平直、调制、双声型顺序，最弱线索的相关性为{near4}，均低于0.70。双声型16米也没有缺失，三项均值{tv[1]:.6f}仍低于0.70。64米的完成均值满足 **调制型＞双声型＞平直型**，调制型为{raw_64.loc['modulated','observed']:.3f}，双声型上界为{raw_64.loc['twovoice','completion_high']:.3f}，其下界为{raw_64.loc['twovoice','completion_low']:.3f}，高于平直型上界{raw_64.loc['flat','completion_high']:.3f}。到256米，三型综合均值上界分别为{upper256}，均低于0.50。这些判断适用于相应测点，连续达标距离还需要明确的插值或拟合曲线。{link('逐测点阈值和排序结果','observed_node_guarantees.csv')}

**用条件敏感性说明需要多强的缺失假设。** 记某单元观测均值为 $r$、缺失比例为 $p$。假设该单元缺失比较的平均相关性与 $r$ 的差绝对值至多为 $\delta$，则完成均值落在 $[r-p\min(\delta,r+1),\ r+p\min(\delta,1-r)]$。允许不同单元向上或向下偏移，$\delta$ 的单位是相关系数。仍用同一IR_LOG传播这些上下界。以下以 $\delta=0.10$ 为例，附件保留0至0.20的六档设定。

{md(conditional_table)}

IR_LOG均值阈值0.50时，若 $\delta\leq0.10$，双声型下界比调制型上界至少长 **{margin(.10,.5):.1f}米**。放宽到0.20后两界重叠，排序无法保证。严格档0.70时，$\delta=0.01$ 下两者的界仍相隔{margin(.01,.7):.2f}米，$\delta=0.02$ 时已重叠。这里的 $\delta$ 由敏感性分析设定，能否满足需要补测或找回被排除的录音。{link('条件完成界','completion_conditional_bounds.csv')} · {link('声型排序能否保证','completion_rank_guarantees.csv')}

**第三，新声样的抽样不确定性仍未识别。**不能把匿名300行按每100行解释成三个真实声样。把这种旧式分块只作为反例，列举27种有放回块抽取；仅改变同一数据的行序，双声型0.70的旧式中央分位范围便如下变化：

{md(positiontable)}

行序变化没有改变本文单元均值与主曲线，却改变了任意块构成的区间。上述分位范围没有总体覆盖含义，跨表共享乱序也不意味着行是真实配对。推广到新叫声所需的分组区间，仍要恢复源叫声、参考录音、远端录音及其跨距离身份。{link('行序诊断完整记录','row_order_diagnostic.csv')}

## 海上回放的参照与第四问接口

按S形0.50均值范围，平直型有{int(pflat.n_beyond_range)}次实测回放距离位于其达标范围之外，其中{int(pflat.responses_beyond_range)}次仍记录到群体回应；调制型的{pmod.radius_m:.1f}米交点位于其最远回放距离{pmod.max_playback_distance_m:g}米以内，范围外{int(pmod.n_beyond_range)}次播放中仍有{int(pmod.responses_beyond_range)}次回应。这里沿用Data02的ResponseYesNo观察口径。回应不等于辨别正确，也不证明这条水库传播曲线错误；它说明声学保真阈值不能作为海上行为概率归零的硬边界。两套实验不逐次配对，只按资料原声型与距离连接。{link('按两种模型和规则核对回放距离','playback_checks.csv')}

第四问应从{link('推荐曲线','recommended_curves.csv')}及{link('推荐阈值和边界状态','recommended_threshold_grid.csv')}读取model_id和rule：均值任务用 **M7/mean**，瓶颈任务用 **M4/all**。保留各自三条指标及同模型另一规则，限制在传播与回放共同支持的距离内。声学输出是保真度，不是已校准的识别成功概率；功能半径的行为门槛仍需独立说明。模型/设置共同达标区间只代表所列假设的交集，不充当真实半径置信下限。

复现入口、固定依赖和文件说明见{repo_link('Q2 README','q2/README.md')}，模型及敏感性定义见{repo_link('融合协议','q2/PROTOCOL.md')}；本次输入与代码哈希见{link('运行清单','run_manifest.json')}。原始CSV、队员论文和队员代码库保持只读。
'''
        if technical:
            body+='''
## 实现与贡献定位

保留首轮M0–M6定义，不把本次扩展伪装为预先未见结果的选型。M7、IR_LOG和log₂样条的具体设置参考队员已交付代码，采用本仓库实现并接受统一验证；不把S形解释为声压传播定律。BLEND逐指标等权混合，不因“集成”名称取得优先地位。M3/M4是本题低复杂度样条，CIR是连续相关性的点估计改造，不借用二项置信区间。

新增价值来自按预测目标拆分选型、明确同模型聚合对照、保存原始下探、用行序反例限制伪重复推断，以及将PAVA缺失完成外界与主模型设置敏感性分开。没有虚构声样分组，没有用剩余相关条数作独立精度权重，没有将同一数据内的误差名次称为统计显著赢家。

还需补测：带真实录音身份的新源声样，在8–32米附近加密测距以判断早期下探是否重复；在对应条件下做听觉辨别校准。增加匿名相关系数条数不能替代这些信息。
'''
        if retention_table is not None:
            section=fr'''## 平均过线与有效比较的达标份额

本轮保留原预测曲线、阈值与半径，增加从原始系数分布直接计算的证据层。对每个声型、表征、已测距离和门槛，记h为有效相关系数中达到门槛的个数、n为有效个数、m为缺失个数。报告h/n，并同时保留有效分母。它回答的是**已提供的有效比较值中，有多大份额达标**。

{md(retention_table)}

三行观测均值均过各自门槛，但有效比较的过线份额只约一半到六成。平直型64米幅度谱即使将全部50个缺失位置都设为通过，完整300个比较位置也至多62%通过。因此，均值曲线过线不能单独支持“高份额比较都保持达标”的结论。若应用另外指定80%等保持份额要求，应公开标为操作情景，不与0.50/0.60/0.70相关门槛混为同一尺度。

若每个缺失位置存在可定义的潜在相关值，完整300位置的达标份额被[h/300,(h+m)/300]约束；无缺失时上下界重合。缺失位置若没有可定义的相关值，这只是完成压力情景。上述界不是95%置信区间。比较值共享录音，不能将n当独立声样数，也不把份额叫企鹅识别概率。三种表征各自统计，不按跨表同行拼出三项联合通过率。

这一层提高的是结果的可解析性和证据可追溯性，没有改变传播拟合方式或默认预测，也没有形成新的连续距离或重新宣称精度提高。原均值范围与此处的原始测点份额共同报告。{link('全部189个测点阈值统计','comparison_retention.csv')}

'''
            body=body.replace('## 原始反弹怎样改变严格门槛的答案',section+'## 原始反弹怎样改变严格门槛的答案')
        return body
    review=Path(review); review.parent.mkdir(parents=True,exist_ok=True)
    review.write_text(text_for(review,True),encoding='utf-8')
    if statement is not None:
        statement=Path(statement);statement.parent.mkdir(parents=True,exist_ok=True)
        statement.write_text(text_for(statement,False),encoding='utf-8')
    print(f'Updated {review}'+(f' and {statement}' if statement is not None else ''))


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--out',type=Path,default=Path('results/q2/fusion'))
    p.add_argument('--review',type=Path,default=Path('review_q2.md'))
    p.add_argument('--statement',type=Path,default=REPO.parent/'output/C_intake/Q2传播距离_论文陈述.md')
    p.add_argument('--no-statement',action='store_true')
    a=p.parse_args();generate(a.out,a.review,None if a.no_statement else a.statement)


if __name__=='__main__':main()
