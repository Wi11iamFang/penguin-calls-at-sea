"""Shared, predeclared design for the Q3 supplementary experiments."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from .audit import load_data

SEED=20261126
LAMBDAS=[.1,1.,10.]
REPO=Path(__file__).resolve().parents[1]
OUT=REPO/'results/q3/supplement'

def data(): return load_data(REPO).reset_index(drop=True)

def splits(d,n=5,group='expID',inner=False):
    ids=np.sort(d[group].unique())
    for a,b in KFold(n_splits=n,shuffle=True,random_state=SEED+(17 if inner else 0)).split(ids):
        tr=np.flatnonzero(d[group].isin(ids[a]));te=np.flatnonzero(d[group].isin(ids[b]))
        assert not set(d.iloc[tr].expID)&set(d.iloc[te].expID)
        yield tr,te

def paired_score_ci(frame,value,model,reference,draws=5000):
    """Mean per-record loss difference, resampling full pairs, fixed OOF fits."""
    p=frame.pivot(index=['expID','csv_line'],columns='model',values=value)
    delta=(p[model]-p[reference]).groupby(level='expID').agg(['sum','count'])
    rng=np.random.default_rng(SEED+81)
    w=rng.multinomial(len(delta),np.repeat(1/len(delta),len(delta)),size=draws)
    sim=(w@delta['sum'].to_numpy())/(w@delta['count'].to_numpy())
    return {'difference':float(delta['sum'].sum()/delta['count'].sum()),'low':float(np.quantile(sim,.025)),'high':float(np.quantile(sim,.975))}

def write_protocol():
    OUT.mkdir(parents=True,exist_ok=True)
    d=data()
    rows=[]
    for f,(tr,te) in enumerate(splits(d)):
        for i in te: rows.append({'csv_line':int(d.iloc[i].csv_line),'expID':int(d.iloc[i].expID),'fold':f})
    pd.DataFrame(rows).to_csv(OUT/'shared_outer_folds.csv',index=False)
    (OUT/'protocol.md').write_text('''# 第3问补充实验：运行前固定的比较规则

本轮只用原始Data02；主事件为播放后叫过，调整播放前叫声数；接近主信标志，原事件敏感性保留。139实验对、278播放全部保留。

所有模块采用相同外层5折：排序expID后KFold(shuffle=True,seed=20261126)。内层3折seed=20261143，模型结构与惩罚选择仅使用外层训练组。固定物理变换，不以全样本拟合预处理。候选岭惩罚0.1/1/10。补充音轨验证按pair_track连同对照整簇分折。

1. 联合概率：原两两主效应；自然声/对照×情境；声型×log距离及log规模；两组交互并存；参考的三阶行为关联。以八格联合对数损失为选模主指标，八格Brier及单行为校准为补充。同时报告自然声侧得分，不能让对照主导评价。
2. 强度：原训练总体均值、训练声型均值、两部分回归；有条件/无条件预测分别评分。原单位RMSE主报、MAE辅助，按expID整对留出。正次数与记录时长分别建模，时长另作截剩余观察窗敏感性。训练内以总体MSE选罚，不能用响应后的启动时间作事前输入。
3. 时间：主端点抬头、任意首声、接近，补任意行为；当前离散风险与发生概率×条件截断时间分布同折比较。主评分固定3/10/30/60秒Brier等权平均，另报0–60逐秒Brier、60秒Brier与同一秒级事件似然，避免连续密度与离散质量直接比较。真实0秒事件保留；0秒另报诊断。时间结构、惩罚在训练内选，固定观察窗未发生者保留。

模型差值的5000次整对bootstrap区间固定折外预测，衡量当前测试实验对构成波动，不包含重训练或选模不确定性；候选比较属探索性，无多重检验校正，不以单个刚过零的区间宣称决定性优胜。模型预测的重拟合区间另标抽样单位及重复次数。

不得覆盖既有主结果。补充输出独立保存，最后依据同口径成绩、简约性与概率一致性更新推荐。此规则文件先于本轮结果创建。
''',encoding='utf-8')
    return d

if __name__=='__main__':write_protocol()
