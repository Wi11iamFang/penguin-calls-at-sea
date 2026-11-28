# 首次行为等待时间与响应强度：方法和解释边界

**本队选择**：时间端点预先指定为首次抬头、播放后首次叫声、首次接近，及三个有效时间的最小值。没有按预测成绩挑一个事件来代替其他事件。主接近口径信标志，另信计时复算接近和任意行为。净增叫声缺逐声时间，因此没有把首次叫声延迟错误地当成净增启动延迟。每条无对应行为记录保留到60秒右删失；9条真实零秒抬头保留为零秒原子。

**原研究做法**：Code1 和 Supplementary3 分别拟合抬头时长的 hurdle 负二项、叫声数的 hurdle Poisson、接近的 Bernoulli；本队新增含删失时间分析。原研究表1将时长定义为第一只开始至最后一只停止，限60秒观察窗。数据却有3条抬头、7条接近的启动时间加时长超过60秒。故原编码时长及 min(记录时长,60-启动时间) 两种解释同时报告，不能宣称恢复了真实完整行为时长。

## 从 Cox 到离散时间

先运行 Efron 并列处理的 Cox 模型，协变量为情境、声型、距离、群体规模、播放前叫声；expID 聚类标准误和残差时间关系记入 time_cox_diagnostics.json。残差相关的 p 值仅是描述性筛查，不是整对校准的比例风险检验。接近对照无事件会造成分离；大量秒级并列及0秒观测也使连续时间精细解释受限。最终用正则化离散风险：0秒单独原子，正时间按(0,1]至(59,60]，事件时刻向上取整，保留60秒终点的删失；发声与接近在0秒的风险固定为0。对原始连续时刻的受限平均等待时间，纯取整误差在0至1秒内（模型误差另计）。

设 h_j(x)=logit^{-1}(a_bin(j)+x'b+I(j<=5)call'c)，S_j=prod_{k<=j}(1-h_k)。基线分段为0、1–2、3–5、6–10、11–20、21–40、41–60秒；有无时间×声型项两路比较。距离除以100，群体规模用log(N/8)，播放前叫声用log(1+count)，这些变换固定而非全数据估计。基线系数惩罚0.01，协变量岭惩罚在0.1、1、10中内层选。未观测晚期事件仍允许很小平滑风险，不能视为实测晚期响应。

按expID随机5折外层、3折内层，外层测试不含训练实验对；内层以完整记录的离散时间负对数似然选惩罚。另报告0–60秒积分Brier和60秒Brier。每个外层训练集内部同时挑选时间结构与惩罚，selected_inner折外成绩评估完整选择流程。最终结构也仅用全数据内层分数选择，并保留两种结构各自的折外成绩；很小的损失差不代表某结构显著优胜。时间模型、八组合模型分别拟合，其60秒概率允许不同；第4问使用联合模型概率表。

## 代表表读法

time_representative.csv含3情境×4声型×3距离×4端点=144行。固定8只、播放前叫声0；p60是60秒内至少一只发生对应行为的模型概率；rmst60_s=E[min(T,60)]是含无响应群体的60秒受限平均等待时间，不是仅回应者的平均延迟。数值越接近60，越常在窗内等不到。median_s空值并标not_reached_by_60s表示窗内中位数未达到，不能解释为无限或0秒。survival_km_summary另给原始连续时间的描述量及仅事件者中位数，两者不可混用。

95%区间为整对expID百分位bootstrap，固定选中的结构和惩罚，不涵盖重复音轨、新海浪音轨或模型选择不确定性。time_representative的observed_at_distance计数是同情境、同声型、同距离的实测支持，未固定群体规模和基线；exact_N8_baseline0_n才是精确条件匹配。no_exact_distance_sample表示无该距离直接观测，distance_extrapolation表示超同声型×情境距离范围；observed_zero是有试验但零事件，和无样本不同。after/mod/150m属于距离外推，searching/mod仅有1–4只的群体，固定8只另标group_extrapolation；两类都并入any_extrapolation。

## 独立时间端点的一致性检查与探索性补充

四个时间端点独立拟合，未强制P(任意行为)位于三端点并集的概率界内。time_endpoint_consistency.csv逐条件检查0–60秒全曲线，主表保留原模型输出并加coherence_violation标志，不能把这些独立边际拼成联合时间分布。time_any_projection_exploratory.csv是明确标注的探索性补充：在每一秒将原任意行为CDF投影到[max(F_H,F_V,F_A), min(1,F_H+F_V+F_A)]，据投影曲线重算p60、RMST和中位时间。四端点200次bootstrap使用相同实验对抽样，逐次投影后计算区间；这些区间同样不含模型选择与音轨不确定性。此投影满足边际并集界，但没有拟合事件间时间依赖，不等同于完整联合时间模型。time_any_projection_oof.csv另对同一外层折内按训练集选出的四端点曲线做投影，给出投影流程自己的折外NLL、积分Brier和Brier60，不能拿原始任意行为模型成绩当作投影成绩。

## 强度

正发声数使用零截断Poisson与零截断NB2对数似然（包括截断归一化）比较，固定岭惩罚1，按同一外层实验对验证。主选较低折外条件对数损失者。条件均值为已经叫过时的次数；无条件均值=该条件首次发声p60×正次数均值。时长用有事件记录的fractional-logit（duration/60，固定岭1）作探索性条件均值，保留0和60边界；原编码60秒不当作独立的真实完整持续时间。两项时长同时给截余窗敏感性，条件均值区间用相同整对bootstrap；无条件乘积没有单独区间，不拿条件区间充当无条件区间。每行另报同情境声型的阳性支持；若整个声型都没有该行为（海浪对照的接近），条件时长分布无法识别，报告均值留空，仅在borrowed_model_conditional_mean留存纯模型借力数值供审计，不能作实证结论。

所有CSV及数字均由本次Data02实跑生成；外部文献只支持设计与方法，不替代本次结果。

## 实跑选模

{
  "heads": {
    "nonph": true,
    "ridge": 1.0,
    "inner_scores_both_structures": {
      "False": [
        [
          1.0309143902456628,
          0.1
        ],
        [
          1.025324890321606,
          1.0
        ],
        [
          1.0330737891756752,
          10.0
        ]
      ],
      "True": [
        [
          1.0286135516181696,
          0.1
        ],
        [
          1.0248278731520102,
          1.0
        ],
        [
          1.0274973360440771,
          10.0
        ]
      ]
    },
    "outer_mean_nll": {
      "False": 0.9819064507915907,
      "True": 0.9800260426983516,
      "selected": 0.9810860201700085
    },
    "outer_mean_ibs": {
      "False": 0.15461385317507076,
      "True": 0.15405014373501108,
      "selected": 0.1543015917836947
    },
    "gradient_max": 0.0005374389789942202
  },
  "vocal": {
    "nonph": true,
    "ridge": 1.0,
    "inner_scores_both_structures": {
      "False": [
        [
          1.2014692396384914,
          0.1
        ],
        [
          1.2064217195183853,
          1.0
        ],
        [
          1.2817352021493031,
          10.0
        ]
      ],
      "True": [
        [
          1.2000183359310006,
          0.1
        ],
        [
          1.1999285338743912,
          1.0
        ],
        [
          1.2672995044905462,
          10.0
        ]
      ]
    },
    "outer_mean_nll": {
      "False": 1.2021213226972296,
      "True": 1.2062868381585425,
      "selected": 1.2008646488872659
    },
    "outer_mean_ibs": {
      "False": 0.12253724863265102,
      "True": 0.12377507165409146,
      "selected": 0.12246881912160618
    },
    "gradient_max": 0.00037098448404759843
  },
  "approach": {
    "nonph": false,
    "ridge": 1.0,
    "inner_scores_both_structures": {
      "False": [
        [
          0.549379263926394,
          0.1
        ],
        [
          0.547727500696383,
          1.0
        ],
        [
          0.5675386828367045,
          10.0
        ]
      ],
      "True": [
        [
          0.5598180408874437,
          0.1
        ],
        [
          0.5498274084618787,
          1.0
        ],
        [
          0.5668232727226757,
          10.0
        ]
      ]
    },
    "outer_mean_nll": {
      "False": 0.5503609160835902,
      "True": 0.5529716078363218,
      "selected": 0.5503609160835902
    },
    "outer_mean_ibs": {
      "False": 0.06680472486641768,
      "True": 0.06519511958947602,
      "selected": 0.06680472486641768
    },
    "gradient_max": 4.3060396757832464e-05
  },
  "any": {
    "nonph": true,
    "ridge": 1.0,
    "inner_scores_both_structures": {
      "False": [
        [
          1.4819031754678849,
          0.1
        ],
        [
          1.4809881574307553,
          1.0
        ],
        [
          1.5278982706356474,
          10.0
        ]
      ],
      "True": [
        [
          1.487246578254858,
          0.1
        ],
        [
          1.4785555674383462,
          1.0
        ],
        [
          1.5140441523172234,
          10.0
        ]
      ]
    },
    "outer_mean_nll": {
      "False": 1.4623649448847138,
      "True": 1.463504009952102,
      "selected": 1.4722449225367726
    },
    "outer_mean_ibs": {
      "False": 0.16066506852730397,
      "True": 0.1593520924637513,
      "selected": 0.16010381303555216
    },
    "gradient_max": 0.00048656630798737943
  }
}

## 自动检查

{
  "representative_rows": 144,
  "expected_rows": 144,
  "distinct_conditions": 36,
  "p_valid": true,
  "rmst_valid": true,
  "fold_pair_overlap": false,
  "bootstrap_replicates": 200,
  "bootstrap_unit": "expID pair; fixed selected model and penalty; excludes new-track and model-selection uncertainty",
  "count_family": "ztnb",
  "count_cv_nll": {
    "ztnb": 2.2708853962839624,
    "ztp": 2.649550385900044
  },
  "duration_conflicts": 10,
  "coherence_violations_at_60": 4,
  "coherence_violations_any_time": 36,
  "max_projection_pp": 4.6327167939665514,
  "note": "Time endpoint fits separate from eight-state joint fit; p60 can differ. Raw independent timing estimates retained with coherence flags; projected-any table explicitly exploratory, bootstrap projected jointly using matching resamples. No before-after-net-increase onset is inferred from first-call latency."
}
