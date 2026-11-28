# 第一问 声学线索与三种分类任务

本轮以解释声学线索为主，区分以下三个问题，避免用一个分数代表不同能力。

- **A 共有测量中的判别线索**：主峰相对基频的位置、到整数谐波的偏离、谱形各有什么增量？保留固定树参照，并检验一个低自由度可解释模型。
- **B 同记录协议下的表格分类**：填写标志能解释多少分数？实际F02/PR数值还贡献多少？高分不解释为未知原声识别性能。
- **C 原始音频识别与模型复核**：仅核查可评价性。提供的三段示例没有108行音频映射，不生成复核准确率。

本实现只使用原Data01和附带音频例子，不引入合成标签，不修补原始测量。自2026-11-28起，A_full/balanced已被采用为Q1主方案；其他模型保留为解释和协议对照。当前统一入口见[q1/README.md](../README.md)。研究范围与停止条件见[PROTOCOL.md](PROTOCOL.md)，实际发现见仓库根目录的[研究结果稿](../../review_q1_research.md)。

## 复现

从仓库根目录运行，Python依赖沿用根目录 `requirements.txt`。`--data` 必须指向原始比赛Data01，程序核验SHA-256；默认在同一目录搜集WAV例子，可用 `--audio-dir` 指定原附件目录。

```powershell
python -m q1.research --data "C:/path/to/Data01_AfricanPenguins_seasurface_calls_acoustics.csv"
python -m q1.research.verify --data "C:/path/to/Data01_AfricanPenguins_seasurface_calls_acoustics.csv"
```

默认结果容器为 `results/q1/research/`。每次运行写入新的 `runs/<run_id>/`；完整数值、图件和语义验证通过后，才原子更新 `CURRENT.json`。验证命令会自动读取当前成功run。`--out`可指定另一个容器或在验证时指向某个具体run目录。

旧版平铺在容器根目录的文件保留为历史归档，新运行不会覆盖它们；它们没有完整封存契约，不能再被旧式PASS当作新运行认证。首次执行上述命令会生成新的可验证run。

`--bootstrap-draws`默认2000；较少次数仅用于执行检查。`--skip-plots`明确发布不含图件的数值run，不继承旧图。训练与计算仍在本地CPU完成，无需模型权重下载。失败run保留诊断状态，之前的CURRENT不变；若计算验证完成但CURRENT写入失败，则该run已完成但尚未发布，可独立验证。

例如用Python取得当前结果目录：

```python
from pathlib import Path
from q1.research.artifacts import resolve_bundle
current = resolve_bundle(Path("results/q1/research"))
print(current / "scores.csv")
```

封存后不要向run目录补写QA日志或手改CSV；缺文件、额外文件或哈希改变会使验证失败。QA及试验草稿应放在run目录之外。修复范围、等价性证据及精度洞察见[FIXES.md](FIXES.md)。

## 结果位置

| 文件 | 用途 |
|---|---|
| `CURRENT.json`（容器内） | 原子发布的当前成功run指针 |
| `run_manifest.json`（run内） | schema-2运行身份、状态、输出哈希、数据与代码来源 |
| `predictions.csv` / `scores.csv` | 三类概率及普通/先验调整判决的独立评分 |
| `comparisons.csv` | 预定比较的按日期成对差值；固定折外结果的探索敏感性 |
| `folds.csv` / `fitting_audit.csv` | 外层/内层分组和训练内预处理依据 |
| `cues.csv` / `harmonic_orders.csv` | 每条录音的声学表达与谐波位置 |
| `beat_pairs.csv` / `beat_summary.json` | 双声型两基频差与脉冲率的类内机制检查 |
| `beat_oof.csv` | 物理恒等规则与训练日期均值的条件留日预测 |
| `audio_readiness.json` | 音频材料的可评价性，不能替代实际听音模型测试 |
| `verification.json` | 绑定当前manifest哈希的验证结论；失败时写为passed=false |
| `figures/` | 结果图与图注、检查记录 |

`ordinary`直接选择最大概率；`balanced`用训练类先验调整判决，属于错误代价取舍。两种规则共用原始预测概率，对数损失与Brier不因改判决而改变。多类Brier为三类平方误差之和再对录音平均。

## 如何使用

先按任务身份读成绩，再看逐类误判与跨年表现。A的增量用于声学线索解释，B用于量化测量/记录协议，C明确当前没有足够资料评价。拍频仅是双声型内的工作假设，不能因为有几个接近的点就填补缺失PulseRate，或把它直接变成三分类规则。

现有16个日期已被多轮开发查看。严格分组和内层选参能控制当前流程的信息边界，但不构成一份从未看过的独立最终测试集。

## 后续声学解释模型

论文阐述见[声学结构与观测过程模型](../acoustic_explanation.md)。该补充围绕已有结果说明结构、数值和记录过程的区别，并增加两项有界诊断，不修改上述分类器。

```powershell
python -m q1.research.explanation --data "C:/path/to/Data01_AfricanPenguins_seasurface_calls_acoustics.csv"
```

输出到 `results/q1/acoustic_explanation/`：记录模式、条件测量分布、频率精度情景界和双声型的双基频参照检验。方法范围见[EXPLANATION_PROTOCOL.md](EXPLANATION_PROTOCOL.md)。新增诊断与原分类实验分开存放，原结果不会被覆盖。

解释诊断入口仍使用独立目录，不属于分类run的CURRENT发布流程；使用`--out`指定新的诊断目录可保留旧归档。其双网格计算已采用等价的批量实现。
