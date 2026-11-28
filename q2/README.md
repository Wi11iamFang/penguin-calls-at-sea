# Q2 融合版可复现入口

当前主结果采用 **M7 S形曲线预测综合均值，M4单调平滑分析最弱线索**。二者都保留同模型的均值/最小值对照，另交付原始反弹、行序反例和IR_LOG缺失完成界。结论见 [review_q2.md](../review_q2.md)，实现约定见 [PROTOCOL.md](PROTOCOL.md)。本目录仅处理Q2；使用Data03–11自带声型，Data02仅作回放距离与观察响应参照，不依赖Q1分类结果。

仓库中的[论文陈述](Q2传播距离_论文陈述.md)可用 `python -m q2.report --statement q2/Q2传播距离_论文陈述.md` 重新生成。

## 完整运行

从仓库根目录执行，使用Python 3.12。固定库版本见 [requirements.txt](requirements.txt)，已有兼容环境可直接使用`python`，无需改动共享环境。

```powershell
python -m venv q2/.venv
q2/.venv/Scripts/python -m pip install -r q2/requirements.txt
$q2Python = 'q2/.venv/Scripts/python.exe'
$q2Data = (Get-ChildItem -LiteralPath '..' -Recurse -Filter 'Data03_correlation1m_flat_call_spectrogram.csv' | Select-Object -First 1).Directory.FullName
# 也可直接指定包含Data02–11的附件date目录。
& $q2Python -m q2 --data-dir $q2Data
& $q2Python -m q2.report
& $q2Python -m q2.fusion_figures
& $q2Python -m unittest q2.test_fusion q2.test_uncertainty -v
```

`python -m q2.fusion --data-dir ...`是同一融合计算入口。默认结果目录为`results/q2/fusion`；主计算、报告与绘图支持`--out`。报告默认更新仓库`review_q2.md`及工作根目录`output/C_intake/Q2传播距离_论文陈述.md`；可用`--review`、`--statement`另设位置，或`--no-statement`只生成方法报告。运行时Data02及九个传播CSV共十个输入均接受固定SHA-256检查；传播表另检查300×7结构和相关系数合法性。输入锁是必需文件，原始输入不被修改。

上述融合版与不确定性测试不依赖历史输出。保留历史结果时，`python -m unittest q2.test_q2 q2.test_fusion q2.test_uncertainty -v`可一并执行历史核验。

无需下载模型或使用队员仓库执行分析。新实现的公式、界限及多起点设置已纳入本仓库；运行清单保留输入、代码与版本信息。复算输出的多位小数用于校验，论文距离取0.1 m，不代表生物学测量达到此精度。

如本机保留队员代码，可额外执行只读一致性核验：

```powershell
& $q2Python -m q2.verify_peer --peer-root ../tmp/zeta-fivecheck-git --data-dir $q2Data
```

该检查是可选的。本次18项实现对照全部通过，最大差为4.44×10⁻¹⁶；证据见`results/q2/fusion/peer_agreement.json`。主流程不需要这个外部仓库。

## 交付表的含义

| 表或模块 | 用途 |
|---|---|
| `validation_scores.csv` / `unified_validation.csv` | 同折的45项单指标、15项均值、15项瓶颈误差，保留失败与边界状态 |
| `validation_predictions.csv` | 各模型逐条折外预测，重算评分的依据 |
| `threshold_ranges.csv` / `threshold_stability.csv` | 各阈值、设置、权重及支持窗；七设置跨度单列 |
| `raw_nodes.csv` / `raw_rebounds.csv` / `raw_first_crossings.csv` | 原始均值、相邻回升与未经单调化的首次失效 |
| `row_order_diagnostic.csv` | 任意100行分块随原序/移位/乱序变化的诊断，不能用作正式区间 |
| `completion_bounds.csv` | IR_LOG专属的缺失完成界，附下界/点估计/上界的状态 |
| `completion_conditional_bounds.csv` / `completion_rank_guarantees.csv` | 缺失单元均值与观测均值的绝对差限制下，IR_LOG交点外界和成对排序保证 |
| `observed_node_guarantees.csv` | 无需拟合，直接检查各已测距离的缺失合法界、达标状态和可保证排序 |
| `recommended_curves.csv` / `recommended_threshold_grid.csv` | 携带模型及用途的下游接口；不再默认为所有用途均用M4 |
| `playback_checks.csv` | 实际回放距离、声学达标和范围外观察响应的参照 |
| `comparison_retention.csv` | 三档相关门槛下，63个声型/表征/距离单元的有效达标份额、原始均值及计划300位置的缺失完成界；不作动物识别率 |
| `models.py` / `fusion.py` / `uncertainty.py` | 模型、统一验证及不确定性诊断实现 |
| `report.py` / `fusion_figures.py` | 从本次结果生成方法报告、论文陈述与图 |

`rule=mean`是三指标加权均值，`rule=all`是三条汇总曲线最小值过线。逐指标曲线均在汇总层面拟合，没有把跨文件同一行当作真实配对。

## 主线的有效比较达标份额

2026-11-28将原始分布份额接入主融合流程：运行 `python -m q2 --data-dir ...` 会自动生成 `comparison_retention.csv`，报告生成器将其加入 `review_q2.md` 与论文陈述。该改动维持原M7/M4预测与半径，增强可解析性和证据追溯，不声称提升预测精度。

每个单元报告原相关性门槛下的通过数h、有效数n、缺失数m、h/n，以及计划300个位置的[h/300,(h+m)/300]完成界；相等算通过。三种表征分别计算，不用跨文件同行恢复联合分布。比较共享录音，不使用二项置信区间。缺失界需要潜在相关值有定义，否则只作完成压力情景。额外80%等达标份额要求若使用，应标为操作选择；当前没有新增这一类默认门槛。

主模型均值曲线回答平均结构保持范围，份额层回答有效比较的原始分布通过情况；两者并列。新层只在七个实测距离给出统计，不自行插值产生新可靠半径。升级记录见 `results/q2/retention_upgrade`，包含原输出保持核验。

`status=crossing`才是窗内交点；`below_near`表示支持窗近端已失败，半径为空而非零；`right_censored`表示至支持窗远端仍达标，数值是窗内可确定的下界；`unsupported`表示算法不支持该预测。平台区间单独保留，等于阈值视为达标并取连续区间右边界。必须一起读取支持窗起止；删4/256 m的结果不能和4–256 m结果直接混合。

`weight=equal`为各1/3；`w_i_j_k`按声谱、幅度谱、包络顺序表示`(i,j,k)/4`。推荐均值模型仍提供权重敏感性，不将这些设计权重解释成企鹅感知权重。

## 文献与任务反思后的诊断入口

2026-11-27新增独立任务诊断，不重新拟合或更换M7/M4。按题设保留三档门槛，另外检查0.40—0.90网格；识别阈值仍为操作假设，不是外部动物实验标定。研究来源和功能验证见 [research/EVIDENCE.md](research/EVIDENCE.md) 与 [research/REPORT.md](research/REPORT.md)。

    python -m q2.task_audit
    python -m unittest q2.test_task_audit -v

默认读取 results/q2/fusion，写入 results/q2/task_audit；可用 --source、--out 指定目录。主融合计算仍按原入口运行；更新融合结果后再运行任务诊断。

| 新输出 | 对应的研究问题 |
|---|---|
| threshold_scores.csv | 每个阈值命中、漏报、错报多少？与恒通过/恒失败基准相比怎样？无某类时相关指标保留不可评估 |
| threshold_point_errors.csv | 哪个声型、哪个留出距离决定了边界错误？是否在阈值±0.05内？ |
| observed_pass_sets.csv | 原距离/log2组件插值下，全部通过区段和近端连续段分别是什么？ |
| fitted_trend_pass_sets.csv | M7/M4趋势的通过集合，明确是归档稠密网格线性近似 |
| near_reference_decomposition.csv | 低相关是4米时已经存在，还是之后继续下降？保留反弹造成的负变化 |
| same_model_rule_controls.csv | 固定模型后，mean与all规则造成多大差异？ |
| same_rule_model_controls.csv | 固定规则后，M7与M4曲线造成多大差异？ |
| manifest.json、任务对齐诊断摘要.md | 输入与代码身份、表义、范围和可读摘要 |

全部通过区段是指定插值或模型的条件结果，不是在每个连续距离都实测过。新模块保留原近端连续范围定义，不把最远通过点替换成旧半径，也不通过4米归一化人为使起点达标。

## 向Q4交接

以`model_id=M7, rule=mean`读取总体保真度；以`model_id=M4, rule=all`读取瓶颈判据。**切换这两组结果同时改变了模型和聚合规则**，因此机制解释必须回到同模型均值/最小值对照。所有声学输出限制在4–256 m，Q4还应进一步取与其回放数据共同支持的距离。

IR_LOG缺失完成界只界定该固定保序管线在完成数据假设下可能输出什么，不能套在M7/M4主值旁充当其误差条。模型/阈值/权重敏感性、缺失完成外界、对新声样的抽样不确定性是三个不同对象；最后一项在缺少真实录音身份时仍不能由本轮数据可靠估计。

## 历史首轮

`results/q2`根目录的七方法结果属于融合前的历史记录，当前权威结果在其`fusion`子目录。`python -m q2 --legacy --data-dir ...`保留首轮计算；历史报告生成器为`q2.legacy_report`，复查时应另指定输出报告位置，避免覆盖当前综述。原七方法预先约定保留于协议前半部分；融合选型基于已经完成的内部比较，不冒充未经选择的外部泛化成绩。

## 线索整合的净增回叫验证

[功能实验结果](research/REPORT.md)已完成冻结M7后的有限补偿与任务权重检验。主整对验证未达到替换条件，因此原M7均值与M4严格对照不变。

    python -m q2.research.functional --validation both --bootstrap 5000
    python -m q2.research.validate_functional
    python -m unittest q2.research.test_functional -v

数据、协议和运行说明见 [research/README.md](research/README.md)。此实验不依赖未提交的Q3模块，也不读取Q1预测；默认写results/q2/functional。代码与结果使用LF以保持Git检出后的字节哈希一致。
