# 历史资料导航

本目录保留 Q1 主线切换前的项目说明，帮助追溯方案演进。当前方案以[根 README](../../readme.md)、[Q1 入口](../../q1/README.md)和[当前 Q1 结果](../../review_q1.md)为准。

## 主线切换前的文档

- [旧项目说明](readme_before_main.md)：原 fivecheck 主线及早期实验命令。
- [fivecheck 自评](review_q1_fivecheck.md)：经典嵌套选模、双视图和两阶段对照的成绩及局限。

这些文件中的“当前”“正文主方案”等词描述的是当时状态，不覆盖现行选择。保留其中的结果以供核对，不将历史分数与新协议直接拼接。

## 仍保留在原位置的研究证据

| 历史阶段 | 入口 | 用途 |
|---|---|---|
| 早期六模型比较 | [comparison](../../results/q1/comparison/) | 六项共有测量下的模型基准 |
| 固定特征增强 | [enhanced](../../results/q1/enhanced/) | 六项与八项表达的得失 |
| 两阶段探索 | [探索自评](../../review_q1_exploration.md) | 硬分流、概率融合与首关错误的影响 |
| fivecheck 经典嵌套流程 | [fivecheck](../../results/q1/fivecheck/) | 当时已采用的主线与跨年对照 |
| 任务拆分与机制检验 | [研究结果](../../review_q1_research.md) | 当前解释证据的实验来源 |
| 工程修复 | [FIXES](../../q1/research/FIXES.md) | 验证完整性、失败隔离及等价加速 |

## 历史命令

从仓库根目录执行，并为重算指定独立输出目录，避免覆盖归档：

```powershell
python -m q1 --data "data/Data01_AfricanPenguins_seasurface_calls_acoustics.csv" --stage fivecheck --out scratch/q1-fivecheck
python -m q1 --data "data/Data01_AfricanPenguins_seasurface_calls_acoustics.csv" --stage core --out scratch/q1-core
python -m q1 --data "data/Data01_AfricanPenguins_seasurface_calls_acoustics.csv" --stage all --out scratch/q1-legacy-all
```

`all` 保持原先“统计、常规模型和 fivecheck”的历史含义。当前分类主线由默认 `primary` 入口运行，解释诊断另用 `q1.research.explanation`。

基础模型权重重跑仍需要 [requirements-foundation.txt](../../requirements-foundation.txt) 及对应权重，参见旧项目说明。本次整合不要求重新下载这些权重，也没有把历史模型概率混入当前完整树。
