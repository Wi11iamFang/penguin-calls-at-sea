# 当前Q2结果入口

**当前权威结果为 [fusion](fusion/selection.json) 融合版 v2：均值预测使用 M7 S形，瓶颈分析使用 M4。**

本目录根下的既有CSV、JSON与`figures`属于首轮七方法/M4方案的历史快照，保留用于追溯，未覆盖或混入新版结果。当前论文陈述、综述和Q4交接应读取：

- [统一验证](fusion/unified_validation.csv)
- [推荐曲线与用途](fusion/recommended_curves.csv)
- [推荐阈值与边界状态](fusion/recommended_threshold_grid.csv)
- [原始节点首次失效](fusion/raw_first_crossings.csv)
- [行序反例](fusion/row_order_diagnostic.csv)
- [IR_LOG缺失完成界](fusion/completion_bounds.csv)
- [完整运行说明](../../q2/README.md)

不可把历史`recommended_curves.csv`的全M4结构当作新版均值与瓶颈的共同默认输出。新版表显式携带`model_id`、`rule`和`role`。
