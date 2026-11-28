> 历史快照：来自提交 `5abeacac58f21807c4a864987a2807ddffa1a36d`。仅保留当时方法与结果，不代表当前主方案。

# 非洲企鹅海上声学通信 · 2026 APMCM C

这个仓库记录四问的研究主线和第 1 问的可复现分析。我们想知道三类叫声靠哪些声学特征区分，这些特征在远处保留多少，以及它们与企鹅群回叫或靠近有什么关系。

后续建模与论文写作以[团队确认的四问研究主线](research_plan_before_main.md)为入口。第 1 问已完成，模型成绩、检验结果及局限见[第 1 问自评](review_q1_fivecheck.md)。

**第 1 问正文采用 fivecheck 的经典嵌套选模。** 主流程逐日留出认对 **67/108，准确率 62.04%，平衡准确率 59.44%，宏 F1 0.5951**。2021 年训练、2022 年测试时，认对 **35/81，准确率 43.21%，平衡准确率 47.82%，宏 F1 0.4298**。双视图 TabICLv2 和我方两阶段模型作为对照。两阶段同时报告原有硬分流与概率融合的完整结果。[逐日成绩](../../results/q1/fivecheck/daily_scores.csv) · [跨年成绩](../../results/q1/fivecheck/year_scores.csv)

双视图逐日／跨年分别认对 **59/108、34/81**，我方两阶段硬分流为 **55/108、37/81**，我方两阶段概率融合为 **57/108、40/81**。跨年时经典主流程找回 15/19 条双声型，软融合找回 2/19 条。自评中列有各方案的查准率、宏 F1、概率损失与类别取舍。[第 1 问自评](review_q1_fivecheck.md)

## 四问的衔接

| 章节 | 采用的方案 | 读者能得到什么 |
|---|---|---|
| 1 · 声型 | 六项共测声学量，日期内秩检验，fivecheck 经典嵌套选模与两类模型对照 | 同日的声学差异，以及换日期、换年份后三类的识别表现 |
| 2 · 传播 | 对声谱图、幅度谱、包络分别建距离曲线。统一比较分段直线、指数、幂律、普通平滑、单调平滑、等序与中心等序七种实现 | 宽松和严格条件下的连续达标范围，以及阈值、权重、共享录音对结论的影响 |
| 3 · 回放 | 自然声与海浪对照按群体实验配对，比较八种动作组合。三种行为分别计时，补充首次任意行为，次数与持续时间另答 | 固定群体 8 只和 50、100、150 米时，各情境如何改变回应的类型、机会与等待时间 |
| 4 · 功能 | 将声学门槛与第 3 问的群体回应概率连接，分别用发声和接近作为联系、招募的代理 | 两种目标的条件性半径，噪声情景下的变化，以及参与个体比例假设的影响 |

总体结构借鉴 Loning 等将传播测量与接收者听觉联系起来的研究。该研究的物种为斑胸草雀。企鹅的三档识别标准、联系／招募评分与噪声情景由本队设定。三组实验按声型和条件衔接，缺少逐录音公共键。后续各章将使用附件的实际声型，第一章的预测误差用于解释这套分类能推广到哪里。[框架研究](https://doi.org/10.1093/beheco/arab107) · [企鹅题源研究的 Methods、Table 1 和 Discussion](https://ore.eu/article/view/1538)

Q2 的形状约束平滑和中心等序曲线分别借鉴 Pya 与 Wood、Oron 与 Flournoy 的方法，是否采用以留出距离的成绩决定。Q3 的八组合建模拟比较 Dai 等的联合二元框架与八类回归，发声主口径为播放后出现叫声，另以超过基线的发声作敏感性分析。Q4 相对基准比较噪声下通信范围的思路可参照 Hatch 等的鲸类研究。[形状约束](https://doi.org/10.1007/s11222-013-9448-7) · [中心等序回归](https://doi.org/10.1080/19466315.2017.1286256) · [多变量伯努利](https://doi.org/10.3150/12-BEJSP10) · [通信空间](https://doi.org/10.1111/j.1523-1739.2012.01908.x)

## 第 1 问的选择

1. **先比较声音。** 按三类统计样本量、中位数和四分位数，绘制特征分布。题源用 Kruskal–Wallis 总体检验与两两秩和检验。沿用队员第三版的改进，在同一日期内置换声型检验总体差异，再限定到当天同时出现两类声音的记录作精确两两比较。对六项总体检验和十八项成对检验分别作 Holm 校正。按日期比较还需要同日记录在零假设下可交换。[题源 Table 2](https://ore.eu/article/view/1538) · [条件置换的一般框架](https://doi.org/10.18637/jss.v028.i08) · [Holm 校正](https://www.jstor.org/stable/4615733)
2. **让分类器回答同一个问题。** 使用 Duration、F01、Fpeak、Q25、Q50、Q75。每次留出一整个日期，其他日期用于训练和必要的内部选参。基频 F02 只在双声型有值，平直型也缺少脉冲率，这两个字段作结构描述。日期、地点、结构性缺失标记均不进入六特征分类器。日期分组借鉴分块验证原则，具体折分是本题设计。[Roberts 等，2017](https://doi.org/10.1111/ecog.02881)
3. **经典嵌套选模为主。** 本仓库接入 Zeta-li 的 `fivecheck` 固定提交 `bcf258a9a275dcfa20fe09f28d15f8ea1c6b1697`。每个外层训练集再按日期分四折，用平衡准确率选择输入表达、核邻域／极端随机树及普通／训练先验调整判决，并列时比较原始概率的对数损失。对数六项可附加相对峰频、到最近谐波的偏差、相对带宽及谱形位置等逐行衍生量。逐日评估的 16 折均选中衍生特征、128 株极端随机树和训练先验判决。具体特征和选择顺序来自上游实现。[上游经典代码](https://github.com/Zeta-li/penguin-calls-at-sea/blob/bcf258a9a275dcfa20fe09f28d15f8ea1c6b1697/v5/第五版实验/classical.py) · [上游预设方案](https://github.com/Zeta-li/penguin-calls-at-sea/blob/bcf258a9a275dcfa20fe09f28d15f8ea1c6b1697/v5/第五版实验/独立分类器预设方案.md)
4. **用完整预测比较三条路线。** 第五版双视图将原六项和声学扩展视图的 TabICLv2 概率等权平均，再按训练类频率调整判决。此前本队的两阶段使用六项版判断双声型，用平直型／调制型专用模型处理其余录音；也报告将两关概率相乘后的三类预测。每条路线共同报告普通准确率、平衡准确率、宏 F1、双声型召回和查准。有有效三类概率时再报对数损失。原先六模型的宏 F1 排名保留在历史探索记录中。[上游双视图代码](https://github.com/Zeta-li/penguin-calls-at-sea/blob/bcf258a9a275dcfa20fe09f28d15f8ea1c6b1697/v5/第五版实验/foundation.py) · [我方两阶段](../../review_q1_exploration.md) · [TabICLv2 模型出处](https://proceedings.mlr.press/v306/qu26a.html)

## 输入与执行

在 [Zenodo 版本 21376649](https://zenodo.org/records/21376649) 下载 `Data01_AfricanPenguins_seasurface_calls_acoustics.csv`，或使用比赛附件 `date` 中的同名文件。程序核验原始字节的 SHA-256 为 `1328f92601a84d81dbf8e1404fa0eeabc36cdf17a7626d9746aa62794827d02e`。结果中的 `row_id=1` 对应 CSV 表头下面第一条记录。

以下 PowerShell 示例从仓库根目录执行。`$data01` 替换为下载的 CSV 路径，Python 3.12 的隔离环境可以按 `requirements.txt` 安装基础依赖。

```powershell
$data01 = "data/Data01_AfricanPenguins_seasurface_calls_acoustics.csv"
python -m pip install -r requirements.txt
python -m q1 --data $data01
```

默认入口生成描述检验、早期四个常规模型和现行主方案。`python -m q1 --data $data01 --stage fivecheck` 单独运行已采用的主方案与对照，同时输出 16 次逐日留出和 2021→2022 两种评估。主流程每次重新拟合，双视图和两阶段默认从带校验的预测复算，常规运行只需要基础依赖。`--stage core`、`statistics`、`classical` 保留早期流程。可用 `--out` 指定结果根目录。[主流程入口](../../q1/fivecheck.py) · [模型选择与逐条结果](../../results/q1/fivecheck/)

如需从冻结权重核验对照，从下方基础模型环境运行 `python -m q1.fivecheck_comparators --data $data01 --cache $weights`。该入口重新推理双视图和两阶段的全部逐日、跨年切分，检查逐条决策与数值误差。第五版的两个概率归档保留原始出处与文件哈希；两阶段的第二关使用本队录音日期和专用分类器的概率。[归档清单](../../q1/assets/fivecheck/manifest.json) · [本机前向核验](../../results/q1/fivecheck/forward_check.json)

```powershell
# 在隔离的 Python 3.12 环境中运行。两个冻结模型均支持 CPU。
python -m pip install -r requirements-foundation.txt
$weights = "../q1-model-cache"
python -m q1.foundation --data $data01 --cache $weights
python -m q1.compare --data $data01 results/q1/classical/oof.csv results/q1/foundation/oof.csv
python -m q1.foundation --data $data01 --cache $weights --model TabICLv2 --offline --ablate
python -m q1.svm_check --data $data01
```

首次运行会下载固定版本的检查点，并验证 SHA-256。本次使用 HTTPS 镜像传输模型文件，脚本默认采用官方地址，运行时可选择 `--hf-endpoint https://hf-mirror.com`。Mitra 的四个原生推理模块取自固定哈希的上游 wheel。权重、依赖和原始数据使用外部路径。[TabICLv2 运行清单](../../results/q1/foundation/run_TabICLv2.json) · [Mitra-v2 运行清单](../../results/q1/foundation/run_Mitra-v2.json)

若要复现自评中的岭模型删组对照，可从仓库根目录运行：

```powershell
python -c "from pathlib import Path; import sys; from q1.data import load_data; from q1.classifiers import ablate; ablate(load_data(Path(sys.argv[1])),Path('results/q1/classical'),'ridge')" $data01
```

**结果入口。** [六模型成绩](../../results/q1/comparison/scores.csv) · [各类混淆计数](../../results/q1/comparison/confusion.csv) · [六模型混淆图](../../results/q1/comparison/confusion.png) · [日期成对重抽样](../../results/q1/comparison/paired_date_sensitivity.csv) · [胜出模型删组结果](../../results/q1/foundation/ablations_TabICLv2.csv)。每个候选的 108 条测试概率见[传统模型逐条预测](../../results/q1/classical/oof.csv)和[冻结模型逐条预测](../../results/q1/foundation/oof.csv)。

## 第 1 问固定特征增强

在原六项上增加 `Q75 − Q25`（能量带宽）和 `Fpeak / F01`（峰频相对第一基频的倍数）。用同一 TabICLv2 检查点、种子和设备重跑原版与增强版，两者使用相同的 16 个日期划分。逐日训练折先验使用其他日期的声型频率分配概率。结果包括按日期配对的差值、双声型误判及删去单个测试日期评分贡献的敏感性。

```powershell
# $weights 指向已缓存且经过哈希校验的 TabICLv2 权重目录。
python -m q1.enhanced --data $data01 --cache $weights
# 有可用 CUDA 设备时，可为两个版本一起指定设备。
python -m q1.enhanced --data $data01 --cache $weights --device cuda:0 --out results/q1/enhanced_cuda
```

在早期六项／八项比较中，增强版准确率为 50.00%，双声型召回率由 33.33% 降至 20.83%；该轮保留六项模型作为后续对照。[两版成绩与逐日先验](../../results/q1/enhanced/scores.csv) · [增强版逐条预测](../../results/q1/enhanced/oof_enhanced.csv) · [按日期配对差值](../../results/q1/enhanced/paired_date_sensitivity.csv) · [选型检查](../../results/q1/enhanced/selection.json)

## 第 1 问探索复核

冻结双声型判断后的专用二分类版认对 55/108，宏 F1 为 0.483，是这轮探索中表现最好的候选。其双声型预测逐条与六项版相同。对照另含五项紧凑特征、固定收缩的二次判别与既有组合规则。[文献证据、复现方法与正文表述](../../review_q1_exploration.md)
