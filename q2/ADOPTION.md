# 当前项目采用的第二问方案

2026-11-28，按用户授权将 `research/q2-acoustic-approach` 的已选方案纳入main。采用范围包括传播、解释层及独立接近模型；没有以本次合并替换Q3联合模型。

| 层次 | 当前采用 | 作用 |
|---|---|---|
| 传播主结果 | M7等权均值 | 估计整体结构保持与条件范围 |
| 严格对照 | M4最弱表征 | 检查是否每条汇总线索都能达标 |
| 解释层 | 达标份额、有限补偿、最低包络要求 | 展示均值掩盖的差异及允许补偿的条件 |
| 功能决策 | 固定Q3概率下的声学／行为限制审计 | 确定哪些范围依赖规则、哪里应停止调整声学层 |
| 行为结构连接 | 已选acoustic二元接近模型 | 用冻结传播结构约束接近预测，简单等模型保留对照 |

声学接近模型按结构与解释偏好采用，原验证仍为清晰预测增益未满足、精度保持不确定。它的概率不能直接覆盖Q3的接近边际；八格归一、共享时间及Q4接口继续沿用当前联合实现。[衔接说明](research/Q3_ACOUSTIC_HANDOFF.md)

## 运行入口

从仓库根目录、既有Python环境执行：

```powershell
python -m q2 --data-dir '包含Data02–11的附件目录'
python -m q2.research.approach_mainline
```

前者复算传播主流程，后者导出已选声学验证证据，并仅拟合已选模型。已有模型参数、标准化与M7身份见[主线工件](../results/q2/acoustic_mainline/README.md)。完整比较见[接近报告](research/ACOUSTIC_APPROACH_REPORT.md)与[结构及决策探索](research/STRUCTURE_DECISION_REPORT.md)。

Wolfram仅承担[核心推导旁路核验](../results/q2/symbolic/README.md)，不参与Python主流水线的运行依赖。

## 历史运行身份保持

原policy、selection和manifest保存生成时的研究分支、scope和`main_updated=false`，以及原数据、代码、评分和输出哈希。这些是历史运行身份，不改写成合并后的状态；本文件说明当前项目采用。现有主线入口不依赖实际Git分支名，纳入main后仍使用同一套冻结证据。

本次不重新拟合M7、不重跑候选搜索、不将旧验证结果包装成新外验。合并范围与回退方法见[整合及补救说明](../docs/integration/Q2_MAIN_ADOPTION_RECOVERY.md)。
