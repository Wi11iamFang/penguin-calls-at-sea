# 第3问补充实验

本轮比较强度预测基准、协变量交互及两种时间建模路线，统一主事件和实验对分折。旧版代码和结果保留，补充结果在`results/q3/supplement/`，结论见仓库根目录`review_q3_supplement.md`。规则在该结果目录的`protocol.md`，于本轮拟合前保存。

在仓库根目录完整运行：

```powershell
python -m q3.supplement --data $data02 --joint-bootstrap 300 --bootstrap 200
```

独立运行三组实验：

```powershell
python -m q3.supplement_joint --bootstrap 300
python -m q3.supplement_intensity --bootstrap 200
python -m q3.supplement_time --bootstrap 200
python -m q3.supplement --summarize-only
```

依赖沿用 `q3/requirements.txt`。Data02 路径见 [Q3 复现入口](README.md)。单独运行各模块前可设置 `Q3_DATA02`。模型在相同事件、测试记录及评分下比较。差值区间按完整实验对重抽，固定已生成的折外预测。

`supplement_validate.py` 独立检查输入追溯、分折、预测约束及评分。`preexisting_manifest.json` 在迁入主分支时保留原快照中 57 项数值产物的保护范围，路径与 CSV 换行采用 Git 标准形式。原快照的文稿、图和源码由 Git 版本记录。

补充候选导出的Q4表须结合补充报告中的推荐状态使用，不能只挑概率更高的表。正文模型是否替换由同口径折外表现、简约性、区间和概率一致性共同判断。
