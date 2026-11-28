# 第一问 当前主方案与解释证据

当前论文主预测器为 **12项完整声学表达的ExtraTrees**，对应上游sevencheck `fixed_both` 和本仓 `A_full`；主比较使用训练先验调整判决 `balanced`。选择声明见[mainline.json](mainline.json)，方法结果见[第1问报告](../review_q1.md)。这是既有验证结果的明确采用，不新增概率混合。

## 三步复现完整第一问

从仓库根目录使用Python 3.12及根目录requirements.txt。`$data01`指向比赛附件date目录中的原始Data01文件，原始字节必须通过SHA-256核验。

```powershell
$data01 = 'C:/path/to/date/Data01_AfricanPenguins_seasurface_calls_acoustics.csv'
# 1. 默认入口：当前分类主方案、必要对照、任务区分与完整验证
python -m q1 --data $data01
# 2. 双基频参照、频率精度敏感性及结构/记录过程解释
python -m q1.research.explanation --data $data01
# 3. 描述统计、日期内总体检验与同日两两非参数检验
python -m q1 --data $data01 --stage statistics
```

第一条默认等价于 `--stage primary`。它运行冻结的研究比较并清楚选择A_full/balanced，不会默认回到旧fivecheck。仍计算对照，是为了给主方案提供相同切分下的解释证据；不能把每个候选都称为主模型。

第二、三条是独立分析入口，不由默认命令自动执行。仓库保留已生成的解释和描述性结果；需要重算时再运行。为保留旧解释或统计归档，可用 `--out` 指定新目录：解释入口将直接写入该目录，统计入口将在所给Q1结果根目录下创建 `statistics/`。

## 读取与验证当前预测结果

```powershell
python -m q1.selection
python -m q1.research.verify --data $data01
```

默认Q1结果根目录为 `results/q1`，分类的成功run位于其 `research/runs/<run_id>/`，由[CURRENT.json](../results/q1/research/CURRENT.json)指向。使用 `python -m q1 --out some/result/root` 时，分类容器为 `some/result/root/research`，相应selection/verify应传 `--out some/result/root/research`。

`selection`只读取具有有效证书的当前封存run，返回主方案的留日与跨年两行完整成绩；不把不同规则的优势指标拼接。普通argmax判决保留为敏感性对照。

`--skip-plots`只对primary生效，发布明确不含图件的数值run；`--bootstrap-draws`默认2000；`--audio-dir`可指定例子WAV目录。结果写入独立run，全部计算验证完成后才更新CURRENT。失败不覆盖上一成功版本，旧根目录平铺结果保留为历史归档。封存目录不应手工增删文件；QA日志写到目录外。

## 主方案与解释怎样配合

| 部分 | 角色 |
|---|---|
| A_full | 用六项共有测量及六项派生量输出三类概率；128棵树、叶最少5条、种子20261126 |
| A_detuning 等固定树对照 | 说明主峰比值、谐波偏离和谱形对固定学习流程的表示收益 |
| 双基频参照与拍频检查 | 在已知双声型内部解释主峰归属和时间起伏，不把F02偷偷加入主分类器 |
| B任务 | 单独量化F02/PR填写协议的标签预测价值，不当成原声识别性能 |
| C任务 | 当前仅3段音频例子，没有108行映射，明确不可评价，未进行LLM听音复核 |

完整阐述见[声学结构与观测过程模型](acoustic_explanation.md)。现有声学统计不等于企鹅听觉机制已经被识别；h也只表示主峰相对指定基频谐波列的偏离。

## 历史入口与测试

`--stage fivecheck`重算旧经典嵌套主线；`--stage classical`为早期常规模型；`--stage core`为统计与早期常规模型；`--stage all`保持原历史合集语义（统计、常规模型、fivecheck），不会被解释为当前primary的快捷别名。旧选择过程见[历史导航](../docs/history/README.md)。

```powershell
python -m unittest q1.mainline_tests q1.research.models_tests q1.research.optimization_tests q1.research.verifier_tests q1.research.artifacts_tests -v
```

生命周期集成测试需要原Data01，可用环境变量 `Q1_RESEARCH_DATA` 指定；找不到原数据时会明确跳过，不伪称已经执行。普通路由和封存契约测试仍可独立运行。

该项目交付的是可复现的研究分析与预测评估，不提供已验证的逐条原音自动识别服务，也没有将交叉验证的许多折模型包装成一个已部署的单一模型文件。
