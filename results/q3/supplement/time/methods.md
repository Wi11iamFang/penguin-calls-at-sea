# 同口径时间模型补充比较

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

## 实跑摘要

```json
{
  "n_rows": 278,
  "n_pairs": 139,
  "bootstrap": 200,
  "fold_seed": 20261126,
  "inner_seed": 20261143,
  "primary_metric": "Mean Brier at 3,10,30,60 s, then equal average over heads/vocal/approach; any reported separately.",
  "primary_scores": [
    {
      "endpoint": "three_primary_average",
      "model": "discrete_nonph",
      "brier4": 0.1095013612506792,
      "ibs": 0.11406686148636025,
      "brier60": 0.12250901444450181,
      "brier0": 0.010526486319001539,
      "nll": 0.9189309812956156
    },
    {
      "endpoint": "three_primary_average",
      "model": "discrete_selected",
      "brier4": 0.10953630064041017,
      "ibs": 0.11410074280965515,
      "brier60": 0.1225891054232057,
      "brier0": 0.010526486319001539,
      "nll": 0.9167633225156243
    },
    {
      "endpoint": "three_primary_average",
      "model": "discrete_shared",
      "brier4": 0.10969372415220716,
      "ibs": 0.11423404256409181,
      "brier60": 0.12268616273707753,
      "brier0": 0.01049890774492377,
      "nll": 0.9129376529315878
    },
    {
      "endpoint": "three_primary_average",
      "model": "selected",
      "brier4": 0.10885016788697982,
      "ibs": 0.11343428196645239,
      "brier60": 0.1217224914100957,
      "brier0": 0.010477003470833158,
      "nll": 0.9301871418922554
    },
    {
      "endpoint": "three_primary_average",
      "model": "two_part",
      "brier4": 0.10926132712326311,
      "ibs": 0.1138012943225911,
      "brier60": 0.12204247394586168,
      "brier0": 0.010477003470833158,
      "nll": 0.9327431379229797
    }
  ],
  "primary_differences": [
    {
      "endpoint": "three_primary_average",
      "model": "two_part",
      "reference": "discrete_selected",
      "metric": "brier4",
      "difference": -0.0002749735171470469,
      "low": -0.0031511761057683245,
      "high": 0.0024216310799948407
    },
    {
      "endpoint": "three_primary_average",
      "model": "selected",
      "reference": "discrete_selected",
      "metric": "brier4",
      "difference": -0.0006861327534303429,
      "low": -0.002921564732933895,
      "high": 0.0012237816218327656
    }
  ],
  "selected_models": {
    "heads": {
      "discrete_selected": "discrete_nonph",
      "selected": "two_part"
    },
    "vocal": {
      "discrete_selected": "discrete_nonph",
      "selected": "discrete_nonph"
    },
    "approach": {
      "discrete_selected": "discrete_nonph",
      "selected": "two_part"
    },
    "any": {
      "discrete_selected": "discrete_nonph",
      "selected": "two_part"
    }
  },
  "occurrence_lambda": 1.0,
  "zero_mass_floor_count": 0,
  "optimizer_failures": 0,
  "interval_scope": "5000 full-pair fixed-OOF resamples for score differences; predictive intervals use matched full-pair refits, fixed selected family/penalties, exclude new track and selection uncertainty.",
  "recommendation": "Judge primary paired differences with interval and coherence; do not replace Q4 probabilities with time margins."
}
```
