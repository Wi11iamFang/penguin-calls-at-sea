# 当前Q2结果入口

**当前权威结果为 [fusion](fusion/selection.json) 融合版 v2：均值预测使用 M7 S形，瓶颈分析使用 M4。**

2026-11-28主线增加[有效比较达标份额](fusion/comparison_retention.csv)，与均值范围共同解读；[升级核验](retention_upgrade/)记录旧预测和半径保持。这是解释性与证据层扩展，不是新模型胜出或企鹅识别概率标定。

本目录根下的既有CSV、JSON与`figures`属于首轮七方法/M4方案的历史快照，保留用于追溯，未覆盖或混入新版结果。当前论文陈述、综述和Q4交接应读取：

- [统一验证](fusion/unified_validation.csv)
- [推荐曲线与用途](fusion/recommended_curves.csv)
- [推荐阈值与边界状态](fusion/recommended_threshold_grid.csv)
- [原始节点首次失效](fusion/raw_first_crossings.csv)
- [行序反例](fusion/row_order_diagnostic.csv)
- [IR_LOG缺失完成界](fusion/completion_bounds.csv)
- [三档相关门槛下的有效比较份额](fusion/comparison_retention.csv)
- [完整运行说明](../../q2/README.md)

不可把历史`recommended_curves.csv`的全M4结构当作新版均值与瓶颈的共同默认输出。新版表显式携带`model_id`、`rule`和`role`。


## 文献反思后的任务诊断

2026-11-27新增 [任务对齐诊断摘要](task_audit/任务对齐诊断摘要.md) 与 [清单](task_audit/manifest.json)。该层读取上面的融合版结果，补全阈值基准、完整通过区段、近端分解与模型/规则分离；没有重拟合或替换主模型。阅读范围结论时应与融合版一起看，不能把诊断标成新一轮精度升级。入口：python -m q2.task_audit。


## 功能任务验证结论

2026-11-27已完成 [线索整合功能验证](../../q2/research/REPORT.md)。有限补偿/任务权重的完整内选流程未通过预定主要增量条件，[decision.json](functional/decision.json)记录保留原整合。此结果未改变上述M7/mean、M4/all生产角色。
