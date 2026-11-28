# 声学结构替代与补偿决策探索

先读[用户报告](../../../q2/research/STRUCTURE_DECISION_REPORT.md)，再按需核对[预先固定的约定](../../../q2/research/STRUCTURE_DECISION_PROTOCOL.md)与[独立验收](verification.json)。

- `structure`：四个固定行为模型的嵌套分组验证、折外概率、训练内调参、成簇差值和容忍判断。
- `decision`：固定传播和行为模型下的最低包络要求、观测支持、条件范围、限制因素及排序边界。
- `figures`：两张单面板图、图源数据及渲染检查；图件论据见[约定](FIGURE_CONTRACT.md)。

当前结论：直接简化距离结构的模型表现最好，声学替代尚未通过精度保持检查；有限补偿已能用作明确线索要求及功能范围敏感性的工具。本轮没有改变Q1/Q2/Q3生产实现，旧结果保持。
