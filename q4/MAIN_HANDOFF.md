# 第四问如何接到正式第三问

本轮基线为远程main已核实提交 `9879d20939055e4fe3dbc5f34193d92c5cfe6835`，含第三问最终觅食情境修正。此前第四问0408721使用较早的110权重调整版。此处明确两种变动来源：更换第三问来源与新增岸上时间分布，不能将前者造成的发声变化记成噪声效应。

## 统一读取的正式来源

| 内容 | 来源 | 第四问如何使用 |
|---|---|---|
| 完整联合模型 | `results/q3/conditional_gate_trial/joint_model.json` | `q4.source`核验采用身份，`q4.acoustic.SignalScenario`调用正式gate加载器 |
| 480个条件的概率与支持 | 同目录`q4_conditional_probabilities.csv` | 零损失逐行重放，条件键与支持标记保留 |
| 首发时钟与等待 | 同目录`shared_time_q4.csv`及已核验Data02事件 | 重放1440条三主行为时间记录与1秒等待积分；再用原始秒值做新情景 |
| 训练外预测与采用依据 | 同目录`joint_oof.csv`、`gate_selection.json` | 来源锁与选型依据，第四问不重新拟合或选择 |
| 非线性连续求根 | `q3/acoustic_boundary.py` | 净功能与海浪对照的展开方程复用同一求根层 |
| 历史源码等价迁移 | `q3/source_provenance.py`与`source_migrations.json` | 使用main已有的精确工件—替代源码登记核验 |

正式事件继续为68次抬头、85次播放后至少一次发声、23次确认接近。净增发声81次、非空接近时间28次不替代这些终点。

## 信号与时间各改哪一层

1. 固定距离、情境、群规模和播放前叫数，把冻结M7的输入改为(1-loss)F。
2. 更新接近供体后，保留110权重以及最新main的觅食情境gate，再重建完整八格。不能只替换接近列，不能漏掉最新gate。
3. 岸上每个完整视频产生自己的有效时间。用该时间将同一完整八格变为已启动行为的八格，再按视频等权混合。
4. 联系、招募、并集、等待及范围均从这一来源导出。连续边界使用混合后的边际保留率；并集保留完整混合中的共同时间关联。

海浪仍是同条件海浪播放基准。时间预算可以限制海浪行为来不来得及启动，但没有增加“船噪本身诱发警戒”的海上回归。岸上警戒比例与海上抬头不是同一个被直接替换的变量。

## 必要的衔接检查

- 原main验证入口`python -m q3 --verify`通过；前三问代码与结果保持原样。
- 零信号损失的480条八格及边际，与正式Q3吻合；接近在本轮来源更新前后保持一致。
- 零岸海迁移恢复新Q3；完整视频混合保持非负与归一。
- 各行为墙钟60秒累计概率等于对应混合八格边际，临界时间取首次通过。
- 所有范围保留支持窗、近端失败、首次交点、再入和右截尾；旧第四问结果不覆盖。

新结果目录为 `results/q4/shore_integration`。[来源变更逐条件表](../results/q4/shore_integration/main_handoff_changes.csv) · [运行身份和输入哈希](../results/q4/shore_integration/run_manifest.json) · [数值核验](../results/q4/shore_integration/validation.json)

在当前工作树根目录执行：

```powershell
python -m q3 --verify
python -m q4.run
python -m q4.run --verify
```

旧结果`results/q4/signal_scenarios`属于0408721版本，保留作历史对照。当前脚本和新结果的哈希由新清单锁定，不重写旧清单。
