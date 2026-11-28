# 非洲企鹅海上声学通信

2026 APMCM C 题研究与复现代码。项目研究三类海面叫声靠哪些线索区分、传播后保留多少结构，以及这些证据如何与群体回应和通信功能衔接。

**Q1 当前主方案是 sevencheck 同源的完整声学表达树，加上独立的声学解释证据。** 预测器采用本仓库的 `A_full`，对应上游 `fixed_both`；解释通过输入对照、双基频参照和时间结构检验建立，不将较弱模型的概率混入主预测。

## 从这里开始

- [Q1 当前方案与运行入口](q1/README.md)：模型选择、命令和结果身份。
- [Q1 声学解释模型](q1/acoustic_explanation.md)：变量含义、假设、机制检验及可用于论文的表述。
- [Q1 当前结果](review_q1.md)：主成绩、对照和适用范围。
- [Q2 传播分析](q2/README.md)：已提交的融合版复现说明。
- [四问研究主线](research_plan.md)：各问接口与尚未交付的部分。

## 当前交付范围

| 问题 | 主分支包含的内容 |
|---|---|
| Q1 声学特征与分类 | 已有当前预测主线、解释证据、分组验证、封存结果和回归测试 |
| Q2 传播退化 | 保留已提交的融合版：M7 预测综合均值，M4 分析最弱线索，附缺失与形状敏感性 |
| Q3 群体响应 | 保留研究计划与接口说明；本次主分支未交付正式实现 |
| Q4 通信效能 | 保留研究计划；本次主分支未交付正式实现 |

Q2 直接使用传播数据自带声型，不把 Q1 的预测标签当成传播拟合真值。各问的“已完成”以本分支跟踪的代码、结果及复现入口为准。

## Q1 的主方案和成绩

原始输入为 Duration、F01、Fpeak、Q25、Q50、Q75 六项共有测量；加入相对谐波与谱形表达后共 12 列。分类器为 **128 棵 ExtraTrees，叶节点最少 5 条，seed=20261126**。主报告沿用训练先验调整的判决，普通 argmax 单列为决策敏感性；对数损失与 Brier 使用调整前的概率。

| 主方案 A_full | 准确率 | 平衡准确率 | 对数损失 ↓ | 双声型召回 |
|---|---:|---:|---:|---:|
| 16 次整日留出，108 条 | 65.74% | 63.74% | 0.8449 | 13/24 |
| 2021→2022，27 条训练、81 条测试 | 43.21% | 38.99% | 1.0122 | 2/19 |

这些数字描述对应验证任务，不能解释为已获得可靠的跨年监测器。完整表达与最简谐波偏离对照表现接近，前者保留较好的概率评分与双声型覆盖。加性模型保留为已检验候选，不参与主预测融合。

本仓库将三个任务分开评价：**A** 检验共有测量中的声学线索；**B** 检验已填写表格中的记录协议信息；**C** 核查原声识别的可评价性。B 的高分不能当成未知声音识别成绩。当前只有三段公开示例 WAV，没有与 108 行测量对应的逐条音频，C 不报告准确率。

F02 与 PulseRate 仍用于条件机制解释：部分双声型主峰更接近第二基频谐波列；简单拍频关系未超过留日均值预测。两列及其填写标志不进入任务 A 的主分类器，也没有用于补造标签或原始测量。

## 复现 Q1

使用 Python 3.12，在独立环境安装根目录的固定依赖。原始数据取自比赛附件 `date` 目录或 [Zenodo 记录](https://doi.org/10.5281/zenodo.21376649)，保留原文件字节。程序按 [Data01 输入约定](q1/data.py) 核验 SHA-256，原始数据不随仓库重复提交。

以下为从仓库根目录执行的 PowerShell 示例：

```powershell
python -m pip install -r requirements.txt
$data01 = "data/Data01_AfricanPenguins_seasurface_calls_acoustics.csv"

# 默认 primary：当前分类主线、预定对照与完整验证
python -m q1 --data $data01
python -m q1.research.verify --data $data01

# 声学解释的两项补充诊断
python -m q1.research.explanation --data $data01

# 原始描述统计、总体与两两非参数检验
python -m q1 --data $data01 --stage statistics
```

默认入口复现分类研究及对照，不自动运行全部四问，也不导出一个可直接处理任意 WAV 的部署模型。解释诊断和描述检验由上面两条命令分别复现。常规 Q1 运行在 CPU 上完成，无需下载基础模型权重。

## 读取结果与验证

当前分类结果容器为 [results/q1/research](results/q1/research/)，[CURRENT.json](results/q1/research/CURRENT.json) 指向最新成功运行。每次运行使用独立 `runs/<run_id>/`，完成数据、模型、图件和语义验证后才更新指针；失败不会把新旧结果混在一起。

当前 run 内的 `scores.csv` 和 `predictions.csv` 分别保存完整成绩与逐条概率；`fitting_audit.csv` 记录训练边界；`run_manifest.json` 与 `verification.json` 绑定运行身份和输出哈希。不要用容器根目录的旧平铺 CSV 代替 CURRENT 指向的结果，也不要手改已封存目录。

解释诊断在 [results/q1/acoustic_explanation](results/q1/acoustic_explanation/)；原始描述检验在 [results/q1/statistics](results/q1/statistics/)。图注、方法约定和验证边界见 [Q1 研究说明](q1/research/README.md)。

回归测试入口：

```powershell
python -m unittest q1.mainline_tests q1.research.models_tests q1.research.optimization_tests q1.research.verifier_tests q1.research.artifacts_tests -v
```

生命周期集成测试需要原始 Data01，可用环境变量 `Q1_RESEARCH_DATA` 指定；缺少数据时会明确跳过。验证器检查完整评估组、任务与日期身份、训练内插补和选参，并拒绝损坏结果；详见[修复与验收说明](q1/research/FIXES.md)。

## Q2 与历史资料

Q2 当前权威入口为 [results/q2/CURRENT.md](results/q2/CURRENT.md)，完整命令和数据要求见 [q2/README.md](q2/README.md)。M7 均值与 M4 瓶颈属于不同用途，读取时同时保留模型、聚合规则和边界状态。

旧 fivecheck、基础模型、增强与两阶段实验继续保留用于追溯。`--stage fivecheck`、`--stage core`、`--stage all` 保持历史执行语义，不代表当前默认主方案。历史报告和命令从[历史资料导航](docs/history/README.md)进入。

## 方法来源

完整声学表达树对齐 Zeta-li 的 [sevencheck 固定提交 77bf51fc](https://github.com/Zeta-li/penguin-calls-at-sea/tree/77bf51fc516bc3f1572694007a6855061c15da22)。其中声学派生量与经典路线可追溯到 [fivecheck 固定提交 bcf258a9](https://github.com/Zeta-li/penguin-calls-at-sea/tree/bcf258a9a275dcfa20fe09f28d15f8ea1c6b1697)。本仓库补充任务拆分、机制证据、复现核查与运行封存，不将同源预测器包装成新的精度突破。

题源实验、数据和声学定义见 [Thiebault 等原研究](https://ore.eu/article/view/1538)。具体统计假设、文献归属与本队选择分别记录在各问文档中。
