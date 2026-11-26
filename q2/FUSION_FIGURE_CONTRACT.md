# Q2 融合版图形约定

绘图沿用已选定的 Python / Matplotlib。保持原始数据、旧版图与队员材料不变。竞赛报告用图，180 mm 宽，PDF/SVG 可编辑文字及 600 dpi PNG，字体最小 7 pt。现有绘图仅继承颜色与排版惯例，统计图形重新按融合版问题构建。

## 图形证据链

1. `profiles_rebound`：S 形曲线描绘整体平均保真度，但单调趋势不能否定原始节点中的早期失效。左图以全七距离原始三指标均值点对照三声型 S 曲线；右图放大双声型 4–40 m 的原始连线、S 与 M4，并显示0.7门槛。脚注从结果表读取双声型三种首次交点，不把放大窗外的 S 交点隐藏。两面板分别是主要趋势和决定性反例。
2. `model_rule_thresholds`：更换聚合规则与更换模型是两个不同因素。2×2 图以模型为列、聚合规则为行，保留 S 均值和 M4 最小值两主任务，也显示同模型另一规则的对照。所有面板使用同一坐标。带是基线、中位数及五次内点删距的确定性跨度，只有七个设置全有窗内交点时绘制；不是置信带。向下三角表示最近距离不达标，向上三角表示到最远距离仍达标。
3. `component_curves`：补充图以三声型分层保留三指标，原始均值点、S 实线与 M4 虚线，用于检查包络瓶颈及某一指标的曲线偏离。不混合不同来源的行。

## 字段与完整性

- 输入 `distance_summary.csv`：call、metric、distance_m、mean，恰为3×3×7单元。对指标均值等权合成原始节点，仅为描述性汇总。
- 输入 `fitted_curves.csv`：model_id、call、distance_m、三指标、equal_mean、all_min；主展示 model_id=M7（S形）或M4。
- 输入 `threshold_ranges.csv`：按model_id、scenario=baseline、rule、weight=equal、threshold、call读取半径和状态。
- 输入 `threshold_stability.csv`：基线半径、crossings/scenarios、min_crossing_m/max_crossing_m及边界计数。
- 曲线按实际距离显示；右侧细节窗为明示的局部放大，没有把窗外数据从计算中移除。源节点、曲线、阈值及敏感性范围不作美化变换。

## 输出核验

每次最终布局 draw 后调用严格面板对齐审计，容限1.5 pt，保存JSON。对每个最终PDF运行文字字号和碰撞审计，再逐面板及整图目视检查。没有真实录音ID，不能为原始均值点画推断性置信区间。原始相关值的SD与样本数量保留在汇总表，图注不把它们暗示为独立生物重复。
