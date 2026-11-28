# 第3问复现入口

在仓库根目录运行（Python 3.12；具体已运行版本见结果清单）：

```powershell
python -m pip install -r q3/requirements.txt
$data02 = 'data/Data02_AfricanPenguins_playbacks_data.csv'
python -m q3.run --data $data02 --joint-bootstrap 300 --time-bootstrap 200
python -m q3.validate --data $data02 --require-time
```

原始数据来自 Andréa Thiebault 的 [Zenodo 数据集，CC BY 4.0](https://doi.org/10.5281/zenodo.21376649) 中的 Data02。本仓库的派生表汇总或重编码回放观察，原始文件请从题目附件或 Zenodo 获取。也可通过环境变量 `Q3_DATA02` 指定输入。已有结果可用 `python -m q3.run --report-only` 重建图文。

依赖：numpy、pandas、scipy、scikit-learn、statsmodels、matplotlib（版本在 results/q3/run_manifest.json）。无需GPU、网络或R。绘图默认使用系统中文字体Microsoft YaHei，非Windows环境须安装兼容中文字体。科研绘图技能审计工具若存在会增加导出前布局检查；无该工具时仍进行自带矩形对齐验证。

## 阅读顺序

1. `../review_q3.md`：行为结论在前、完整代表表、验证、模型与自评。
2. `../results/q3/figures/joint_probability_shift_100m.pdf`：八组合主图；50、150米为同版补图。
3. `../results/q3/representative_table.md`：36条件、四时间端点的主表；`representative_table_intervals.md`给完整区间。
4. `../results/q3/event_dictionary.md`：原始行号、两套发声定义、接近冲突与删失编码。
5. `../results/q3/evidence_notes.md`：题面、原研究、本队方法和本次数字的出处区分。

## 第4问读取约定

`results/q3/q4_conditional_probabilities.csv` 含3情境×40个距离（5–200米、每5米）×4声型=480行，固定8只、基线叫声0。`p_000`到`p_111`是同一联合分布，顺序为抬头/发声/接近；联系代理为`p_vocal`，招募代理为`p_approach`，两者可直接由对应八格相加复算。`p_any=1-p_000`。`distance_extrapolation`和`group_extrapolation`必须过滤或单列。该网格不是新增实验；min–max内也未保证局部支持。`distance_cell_n`只匹配距离、声型、情境，`exact_condition_n`还匹配8只和基线0；无样本格的0计数不表示零响应。

`*_pair_lo/hi`与`*_track_lo/hi`为固定选模后的95%百分位bootstrap区间。前者重抽139实验对，后者重抽28自然音轨簇并带上每对对照；都不包含换一条海浪对照录音的不确定性。不能逐格独立抽取区间端点组装成概率分布。第4问噪声情景若混合自然声和对照八格，须先匹配Context/Distance/Npenguins/VocalNcallsBefore，保持和为1。

`joint_original_vocal_probabilities.csv`为原净增口径敏感性；`joint_approach_time_probabilities.csv`为信接近计时敏感性。时间模型另行拟合，概率不能替换上述联合表的部分列。首次任意行为的逻辑投影及未约束模型分别保留，详见时间方法文件。

## 模块

- `audit.py`：事件、配对差、支持、输入哈希。
- `joint.py`：八类多项和两两伯努利；完整嵌套整对/音轨验证；cluster bootstrap。
- `time_intensity.py`：Cox诊断、删失时间、正次数与记录时长、敏感性。
- `figures.py` / `report.py`：从实跑CSV重建图与中文稿。
- `validate.py`：独立复算验收；不会重估或覆盖输入。

模型的概率是群体至少一只行动的概率；不是单只企鹅概率。研究目标与定义依照已确认主线，未以预测成绩替换行为端点。未知重复个体、日期效应、观察者判读误差及单一对照音轨是现有数据限制。
