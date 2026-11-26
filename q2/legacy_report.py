"""Build the unified table, handoff tables and review from computed Q2 outputs."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from .models import METHODS

NAMES={'flat':'平直型','modulated':'调制型','twovoice':'双声型'}


def md(df):
    def fmt(v):
        if pd.isna(v): return '—'
        if isinstance(v, (float,np.floating)): return f'{v:.5f}'
        return str(v)
    return '| '+' | '.join(df.columns)+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n'+\
           '\n'.join('| '+' | '.join(fmt(v) for v in row)+' |' for row in df.itertuples(index=False,name=None))


def main():
    ap=argparse.ArgumentParser(__doc__)
    ap.add_argument('--out',type=Path,default=Path('results/q2'))
    ap.add_argument('--review',type=Path,default=Path('review_q2.md'))
    args=ap.parse_args(); out=args.out
    def read(name):return pd.read_csv(out/f'{name}.csv')
    score=read('validation_scores'); metric=read('validation_by_metric')
    diag=read('fit_diagnostics'); ranges=read('threshold_ranges'); st=read('threshold_stability')
    s=read('distance_summary'); ranks=read('score_rank_sensitivity')
    settings=read('setting_validation_scores')
    unified=score.copy(); unified['implementation']=unified.method.map(METHODS)
    for m in ['spectrogram','amplitude_spectrum','envelope']:
        unified[f'mae_{m}']=unified.method.map(metric[metric.metric==m].set_index('method').mae)
    for method in METHODS:
        d=diag[(diag.method==method)&(diag.scenario=='baseline')]
        mask=unified.method==method
        unified.loc[mask,'full_fit_failures']=(d.status=='failed').sum()
        unified.loc[mask,'illegal_full_curves']=d.outside_legal.sum()
        unified.loc[mask,'curves_with_rebound']=(d.increasing_segments>0).sum()
        for threshold in [.5,.7]:
            t=st[(st.method==method)&(st.rule=='mean')&(st.threshold==threshold)]
            unified.loc[mask,f'max_mean_range_span_t{threshold}']=t.crossing_span_m.max()
    unified.to_csv(out/'unified_validation.csv',index=False,encoding='utf-8-sig',float_format='%.10g')
    chosen=ranges[(ranges.method=='M4')&(ranges.scenario=='baseline')&(ranges.weight=='equal')]
    chosen.to_csv(out/'recommended_threshold_grid.csv',index=False,encoding='utf-8-sig',float_format='%.10g')
    read('fitted_curves').query("method=='M4'").to_csv(out/'recommended_curves.csv',index=False,
                                                          encoding='utf-8-sig',float_format='%.10g')
    rows=[]
    for call in NAMES:
        row={'声型':NAMES[call]}
        for t in [.5,.6,.7]:
            for rule,label in [('mean','均值'),('all','全部')]:
                r=chosen[(chosen.call==call)&(chosen.threshold==t)&(chosen.rule==rule)].iloc[0]
                row[f'{label} t={t}']=f'{r.radius_m:.1f} m' if r.status=='crossing' else (
                    '≥256 m' if r.status=='right_censored' else '4 m 已不达标')
        rows.append(row)
    examples=pd.DataFrame(rows)
    stable=st[(st.method=='M4')&(st.rule=='mean')&st.threshold.isin([.5,.7])].copy()
    stable['声型']=stable.call.map(NAMES)
    stable['范围（m）']=stable.apply(lambda r:f'{r.min_crossing_m:.1f}–{r.max_crossing_m:.1f}',axis=1)
    stable=stable[['声型','threshold','范围（m）']]
    ords=read('call_order_sensitivity')
    os=ords[(ords.method=='M4')&(ords.scenario=='baseline')&(ords.weight=='equal')&(ords.rule=='mean')]
    order_summary=os.groupby(['descending_order','strict_identified']).threshold.agg(['min','max','count']).reset_index()
    ws=ranges[(ranges.method=='M4')&(ranges.scenario=='baseline')&(ranges.rule=='mean')&ranges.threshold.isin([.5,.7])]
    weight_summary=ws.groupby(['call','threshold']).agg(min_radius=('radius_m','min'),max_radius=('radius_m','max'),
        below_near=('status',lambda x:(x=='below_near').sum()),right_censored=('status',lambda x:(x=='right_censored').sum()),
        settings=('status','size')).reset_index()
    weight_summary.to_csv(out/'weight_sensitivity_summary.csv',index=False,encoding='utf-8-sig')
    source=read('validation_predictions')
    residual_summary=source[source.split=='interior'].groupby(['method','distance_m']).apply(
        lambda x:pd.Series({'mean_signed_error':(x.prediction-x.observed).mean(),
                           'positive_errors':int((x.prediction>x.observed).sum()),'n':len(x)}),include_groups=False).reset_index()
    residual_summary.to_csv(out/'residual_structure.csv',index=False,encoding='utf-8-sig')
    rec=dict(recommended='M4',runner_up='M3',recommendation_type='descriptive_main_display',
             maegap=float(score.iloc[1].mae-score.iloc[0].mae),no_significance_claim=True,
             supported_distance_m=[4,256],coordinate='actual distance',primary_aggregation='mean',
             threshold_examples=[.5,.6,.7],thresholds_are_assumptions=True,
             confidence_intervals_available=False)
    (out/'selection.json').write_text(json.dumps(rec,indent=2),encoding='utf-8')
    short=unified[['rank','method','mae','rmse','mae_spectrogram','mae_amplitude_spectrum','mae_envelope']].rename(
        columns={'rank':'名次','method':'方法','mae':'MAE','rmse':'RMSE','mae_spectrogram':'声谱 MAE',
                 'mae_amplitude_spectrum':'幅度谱 MAE','mae_envelope':'包络 MAE'})
    text=f'''# Q2 传播建模：实跑、自评与复现

2026-11-26。范围仅 Q2。推荐 **M4 简化单调约束三次 B 样条**作为正文主展示，保留 **M3 低自由度普通惩罚样条**作为形状对照。M4 的主 MAE 为 {score.iloc[0].mae:.5f}，M3 为 {score.iloc[1].mae:.5f}，差 {score.iloc[1].mae-score.iloc[0].mae:.5f}；这是内部有限声样的插值比较，不是统计显著的唯一赢家。

## 统一验证

Data03–11，使用附件自带三声型、三个相关性指标和七距离。共有 {int(s.n_pairs.sum())} 个非缺失相关值、{int(s.missing.sum())} 个缺失格；每个距离单元实际为 {int(s.n_pairs.min())}–{int(s.n_pairs.max())} 个重复配对相关值。它们不等于独立录音数。无跨表逐录音键，各指标单独拟合，曲线层面等权合成。

首轮取非缺失均值，距离等权。整段留出 8、16、32、64、128 m；九条曲线各五次预测，共 45 项/方法，七方法共 315 项。每折只用剩余六距离。主分数为 45 项绝对误差均值；因每曲线恰好五项，它等于九条曲线 MAE 的等权平均。4/256 m 留出不混入排名。

{md(short)}

七项主验证全部完成，0 个求解失败；七项完整拟合的九条曲线均在 [-1,1] 内。统一表另含分指标 MAE、失败/越界计数和阈值跨度：[unified_validation.csv](results/q2/unified_validation.csv)。

M4 的包络误差仍最大（0.05961）；单看声谱，M5 的 0.04558 优于 M4 的 0.05034，因此没有把总分解释为每个指标都最好。误差方向及逐距离结构见 [residual_structure.csv](results/q2/residual_structure.csv)、[training_residuals.csv](results/q2/training_residuals.csv)；原始反弹均保留，M4 通过平滑折中，并未删掉反弹点。

## 七项实现与选择理由

固定设置在首跑前写入 [PROTOCOL.md](q2/PROTOCOL.md)。

- M0：实际距离分段线性，零调参，可解释但主误差略高；单独 log2 变体 MAE 0.06189，未替换主版本。
- M1：两参数指数 A exp[-b(d−4)/252]，无平台偏置；MAE 0.06291，未入前二。
- M2：两参数幂律 A(d/4)^(-b)，无平台偏置；MAE 0.09664、平均有符号误差 −0.07645，系统低估较明显。本轮结论仅针对这个简约版本，不否定所有幂律模型。
- M3：三次 B 样条单平滑项，4 个基系数、无内部结点、二阶差分惩罚，按训练距离设计矩阵把未约束有效自由度固定为 3。它借鉴 Code2 的低复杂度思路，**不是原 mgcv k=3 实现的完全复现**。主误差第二，保留。
- M4：与 M3 相同基函数和惩罚，系数非增并界于 [-1,1]，凸二次目标由 SLSQP 求解；这是简化形状约束样条，**不是完整 SCAM**。主误差第一、无需响应驱动选参，单调性便于定义连续范围，因此选作正文主线。[Pya 与 Wood](https://doi.org/10.1007/s11222-013-9448-7)
- M5：等距离权重非增 PAVA，原结点间线性插值。均值口径第三，但中位数口径第一（0.05209），仍是有竞争力的简明对照。
- M6：将非增违例/内部相等块移到距离和响应的等权中心，端部合并时补水平段；这是连续相关性的 CIR 点估计改造。没有使用原二项置信区间或迁移其理论保证。主误差 0.05923，未入前二。[Oron 与 Flournoy §2–3](https://arxiv.org/html/1701.05964v1)

主排名差距小：删掉五个测试距离中的任一折对总分的贡献后，M4 四次第一，删掉 128 m 后 M5 第一；这是重汇总已得折外误差，不是新的独立验证。中位数下 M5/M4/M3 的 MAE 分别为 0.05209/0.05219/0.05235。不能宣布稳定唯一赢家。

深入只保留 M4/M3。固定自由度改为 2.5/3.5 后，M4 的主验证 MAE 为 0.05343/0.05445，M3 为 0.05343/0.07864。M4 对这组复杂度改动的预测表现更稳定，但**不是每个声型的阈值跨度都更小**；完整删距、中位数和形状敏感性仍全部报告。没有挑选这些变体重新替换首轮分数。

## 条件范围与阈值稳定性

定义 r(t)=从 4 m 起连续满足曲线≥t 的右端点；遇到首次不达标即停止，后面的反弹不恢复范围。平台恰等于阈值时取右边界并保留平台区间；4 m 未达标记 below_near，256 m 仍达标记 right_censored，不把它们写成 0 m 或精确 256 m 半径。阈值数值用于“潜在识别/识别/可靠识别”三档情景，**未经行为识别实验校准**。

M4 全数据拟合，0.5/0.6/0.7 三档示例：

{md(examples)}

“全部”要求三条指标汇总曲线分别过同一阈值，等价于三曲线最小值过线；不是逐录音联合成功率。所有达标范围的左端是 4 m。包络构成主要瓶颈，等权平均允许声谱/幅度谱的高值补偿包络，因此两规则的差异必须随正文结果展示。

特别是调制型全部过线 t=0.7 的约 4.9 m 非稳健：原 4 m 包络均值仅 0.67484，平滑将近端拟合到略高于 0.7；七个基线/中位数/删内点情景中只有五个出现交点，另外两个在近端失败。它不能作为实测支持的“可靠识别证据”。平直型、双声型在此规则下均从近端失败。

下表仅为基线、中位数和五次内点删距（共七设置）的交点最小–最大范围，**不是 95% 置信区间**：

{md(stable)}

三项均过线 t=0.5 的相应范围：平直 32.1–41.7 m、调制 65.4–100.5 m、双声 70.4–94.7 m；调制与双声排序会改变。更严格阈值下还会改变是否在 4 m 达标。完整表用 crossings/below_near/right_censored 计数记录，不仅汇总成功情景。

0.40–0.90（步长 0.01）阈值扫描显示，等权平均的声型排序也不固定：

{md(order_summary)}

strict_identified=False 表示存在近端失败、右边界截尾或并列，此时字符串排序只用于检索，不是严格的生物学排名。

权重扫描采用等权及步长 0.25 的 15 个单纯形格点（含单指标极端，共 16 设置）。下面范围是这些设计设置间的最小/最大有限端点；below_near 单独计数，不能只看最小–最大就认定均可识别：

{md(weight_summary)}

缺失敏感性：若缺失相关值比同距离观测均值低 0.1，等权 t=0.5 范围变为 85.8/152.2/177.3 m（平直/调制/双声）。若缺失填 0，则为 70.4/125.6/113.4 m，双声与调制发生倒序。双声在 128 m 缺 110/300 格，是排序对缺失假设敏感的重要数据缺口。填 −1/+1 为相关系数合法边界的极端压力情景，经拟合后产生的范围**不声称是严格识别界或概率区间**。

## 边界诊断与适用范围

单独留出 4 m 时 M4 MAE 0.02535；留出 256 m 时 M4 MAE **0.47439**（M3 0.54292），显示端段外推不可靠。M0 使用端段斜率延拓；M1/M2 使用自身公式；M3/M4 使用多项式延拓，并不保证训练窗外单调或合法。M5/M6 的 18 个边界预测各记 unsupported，无边界分数。没有用端点常值冒充外推能力。

删 4 m 的阈值情景从 8 m 起，删 256 m 的情景只到 128 m，已单列支持窗，未与 4–256 m 的稳定性区间混合。Q4 应读取 [recommended_curves.csv](results/q2/recommended_curves.csv) 或序列化参数，仅在 Q2 与回放共同支持的距离上衔接；不可将未达标状态当 0、把右截尾值当精确半径。

## 复现与交付

入口与命令见 [q2/README.md](q2/README.md)，固定依赖见 [q2/requirements.txt](q2/requirements.txt)。原始文件仍在附件目录；九个输入 SHA-256 锁在 [expected_inputs.json](q2/expected_inputs.json)，输入不符会拒绝运行。运行清单记录 Python/库版本、输入哈希、脚本哈希、固定折和前二候选：[run_manifest.json](results/q2/run_manifest.json)。

- [统一验证表](results/q2/unified_validation.csv)、[315 项主验证及 126 项边界预测](results/q2/validation_predictions.csv)、分声型/指标/距离/曲线评分均已保留。
- [全部阈值与情景](results/q2/threshold_ranges.csv)、[稳定性汇总](results/q2/threshold_stability.csv)、[声型排序敏感性](results/q2/call_order_sensitivity.csv)、[固定设置验证](results/q2/setting_validation_scores.csv)。
- [M4 主模型参数与其他模型参数](results/q2/fitted_parameters.json)、[推荐曲线](results/q2/recommended_curves.csv)、[推荐阈值网格](results/q2/recommended_threshold_grid.csv)、[选择记录](results/q2/selection.json)。
- [主曲线图](results/q2/figures/main_curves.pdf)、[阈值图](results/q2/figures/threshold_sensitivity.pdf)，同时有可编辑 SVG 和 PNG；图中敏感性带不是统计区间。

九项自动核验覆盖 PAVA 与独立库对照、CIR 合并中心与端点、首次交点/反弹/平台、边界不支持、单调性、完整留出及宏平均评分、篡改测试响应不影响该折预测、网格交点与解析三次根（误差 <0.001 m）、全部过线范围不大于均值范围。输出数值保留多位用于复算，正文范围只报 0.1 m，不表示测量达到此精度。

每类仅三个源叫声，共享参考/接收录音使相关值依赖。未启用逐行 bootstrap、交叉随机效应区间或心理测量拟合；真实录音 ID 和同条件识别成功/失败资料仍缺失。阈值、权重、缺失与曲线形状的结果是设计敏感性，不是物种识别距离的概率结论。
'''
    args.review.write_text(text,encoding='utf-8')
    print(f'Wrote {args.review} and unified/handoff tables')


if __name__=='__main__':main()
