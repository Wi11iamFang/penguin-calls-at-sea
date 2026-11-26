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
| `models.py` / `fusion.py` / `uncertainty.py` | 模型、统一验证及不确定性诊断实现 |
| `report.py` / `fusion_figures.py` | 从本次结果生成方法报告、论文陈述与图 |

`rule=mean`是三指标加权均值，`rule=all`是三条汇总曲线最小值过线。逐指标曲线均在汇总层面拟合，没有把跨文件同一行当作真实配对。

`status=crossing`才是窗内交点；`below_near`表示支持窗近端已失败，半径为空而非零；`right_censored`表示至支持窗远端仍达标，数值是窗内可确定的下界；`unsupported`表示算法不支持该预测。平台区间单独保留，等于阈值视为达标并取连续区间右边界。必须一起读取支持窗起止；删4/256 m的结果不能和4–256 m结果直接混合。

`weight=equal`为各1/3；`w_i_j_k`按声谱、幅度谱、包络顺序表示`(i,j,k)/4`。推荐均值模型仍提供权重敏感性，不将这些设计权重解释成企鹅感知权重。

## 向Q4交接

以`model_id=M7, rule=mean`读取总体保真度；以`model_id=M4, rule=all`读取瓶颈判据。**切换这两组结果同时改变了模型和聚合规则**，因此机制解释必须回到同模型均值/最小值对照。所有声学输出限制在4–256 m，Q4还应进一步取与其回放数据共同支持的距离。

IR_LOG缺失完成界只界定该固定保序管线在完成数据假设下可能输出什么，不能套在M7/M4主值旁充当其误差条。模型/阈值/权重敏感性、缺失完成外界、对新声样的抽样不确定性是三个不同对象；最后一项在缺少真实录音身份时仍不能由本轮数据可靠估计。

## 历史首轮

`results/q2`根目录的七方法结果属于融合前的历史记录，当前权威结果在其`fusion`子目录。`python -m q2 --legacy --data-dir ...`保留首轮计算；历史报告生成器为`q2.legacy_report`，复查时应另指定输出报告位置，避免覆盖当前综述。原七方法预先约定保留于协议前半部分；融合选型基于已经完成的内部比较，不冒充未经选择的外部泛化成绩。
