# 论文引文、原始资料与分析证据对应表

原论文与数据集请分别引用。原研究给出回放设计、行为记录方式与生物学背景；本仓研究包给出示例复核和观测误差压力测试。下表可用于图注、方法、补充材料及数据可用性声明。[BibTeX](references.bib)

| 论文中的内容 | 一手来源与定位 | 本项目得到的材料或结果 |
|---|---|---|
| 刺激和对照、群体观察单位、播放后一分钟窗口 | Thiebault, Huetz, Aubin, Pichegru, Carpenter-Kling, McInnes & Charrier (2026), *Contact and recruit – the importance of acoustic communication in the foraging strategy of a flightless seabird*, **Open Research Europe**, v1.0，“Playback experiment”及“Data availability”。每条自然声轨将同一叫声重复三次。[论文 DOI](https://doi.org/10.12688/openreseurope.24618.1) | [本研究假设与范围](README.md#q3) |
| 20份题源附件、授权与数据版本 | Andréa Thiebault (2026), *African penguins sea-surface vocalisations and playback experiment at sea*, Zenodo，记录21376649，CC BY 4.0。[数据 DOI](https://doi.org/10.5281/zenodo.21376649) · [版本文件清单](https://zenodo.org/records/21376649) · [许可](https://creativecommons.org/licenses/by/4.0/) | [题内文件与公开文件名、大小、MD5、SHA-256](source/inventory.json) · [附件内部键与关联边界](source/README.md) |
| 群体原始记录、播放轨道与VR回应声型 | [Data02 原表](https://zenodo.org/records/21376649/files/Data02_AfricanPenguins_playbacks_data.csv?download=1)；[原作者 Code1](https://zenodo.org/records/21376649/files/Code1_AfricanPenguins_playbacks_analyses.R?download=1)，行687–730的刺激类型与VR1比较。该段原代码按原发声标志筛选，本项目的正式V取播放后次数大于零 | [事件字典](../../results/q3/event_dictionary.md) · [全部回放筛查表](results/record_screen.csv) · [分声型计数](results/paired_bounds.csv) |
| 可追溯的弱声候选、两次盲读及图像出处 | [Supplementary 2 原片](https://zenodo.org/records/21376649/files/Supplementary2_Video_recordings_of_a_playback_experiment.mp4?download=1)；题源 Supplementary 5 示例音见[附件索引](source/references.json) | [Terra与Astra的任务、实际输入、弃用记录与解盲](review/README.md) · [图源哈希与裁区](figure/provenance.json) · [可引用PDF](figure/spectrum_frame_8p9s.pdf) |
| 正式Q3和原八格基线的同折比较 | [配对留出的基线概率](../../results/q3/joint_oof_pair_bernoulli.csv) · [音轨留出的基线概率](../../results/q3/joint_oof_track_bernoulli.csv) · [正式模型折外概率](../../results/q3/conditional_gate_trial/joint_oof.csv) | [两套评分与情景界](results/q3_fixed_oof_comparison.csv) · [8,192种配置的逐项记录](results/q3_label_assignments.csv) |
| Q4的原联系范围、声学要求和净行为要求 | [Q3正式联合模型](../../results/q3/conditional_gate_trial/joint_model.json) · [Q2冻结传播参数](../../results/q2/fusion/fitted_parameters.json) · [Q4已有连续范围](../../results/q4/shore_integration/boundaries.csv) | [完整支持区间的偏差容忍量](results/q4_continuous_margin.csv) · [固定100米的算例](results/q4_tipping_point.csv) · [代码、数据哈希与版本](results/model_manifest.json) |

**建议的贡献说明。** Thiebault等提供原始回放与示例素材。我们对其中的音轨做时间定位、波形与谱图转换，对原帧截取水面区域；Terra 和 Astra 的作用是定位和复核候选。13行筛选由题源逐声编码和明确假设给出，穷举与连续区间求解由本仓代码完成。读图结果、实测记录、假设配置和模型容忍量分别报告。论文引用本仓的原创新结果时，宜使用所用Git提交的永久链接；源数据及所有派生声画材料的归属按 CC BY 4.0 标示。
