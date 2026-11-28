# 声学接近模型：已采用的Q2行为衔接主线

项目按用户明确选择采用声学 `acoustic` 为第二问的独立接近结构主线，简单等模型保留对照。[当前项目采用](../../../q2/ADOPTION.md)、[原分支采用声明](../../../q2/research/approach_mainline.json)与[原验证证据](../acoustic_approach/README.md)分开，预测增益未确立和精度保持不确定的历史判断不变。

```powershell
python -m q2.research.approach_mainline
python -m q2.research.validate_approach_mainline
```

主线导出保留原声学OOF与评分，并仅对已选声学模型生成全数据拟合；全数据调参不是新的外部验证。本目录是独立二元模型的分支工件，不是Q3八格联合模型的替代文件。

- [selection.json](selection.json)记录分支采用理由和保持不确定的验证结论。
- [selected_oof.csv](selected_oof.csv)与[selected_scores.csv](selected_scores.csv)原样保留两种验证中的声学结果，没有重新计算外层成绩。
- [final_model.json](final_model.json)保存全数据主线模型及恢复预测所需的标准化、系数、M7身份；固定集合内选出的C为0.1。
- [full_training_tuning.csv](full_training_tuning.csv)记录仅针对声学方案的C选择，不与旧外层成绩混用。
- [verification.json](verification.json)独立检查15次调参拟合、最终模型和原证据保持。

4–256米是M7声学输入域；行为训练的全局距离范围为5–200米。合法输入不意味着对应声型、情境和群体规模都有联合观测支持，真正接入Q3时仍需保留其支持标志。

合并前main版本及第三问接口影响见[衔接检查](../../../q2/research/Q3_ACOUSTIC_HANDOFF.md)与[机器检查](main_compatibility.json)。这些文件保存原核查身份；本次将已采用方案纳入main，但没有覆盖Q3联合模型或Q4结果。
