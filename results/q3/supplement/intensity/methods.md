# 响应强度补充实验：是否胜过简单均值

本轮使用Data02全部278播放/139实验对。主发声为播放后出现叫声；所有回归含log(1+播放前叫声数)。主测量为VocalNcalls、HeadsUpDuration、ApproachDuration；净增数VocalRelNCalls及两项截余窗时长为补充。Duration_capped=min(Duration,60-Latency)，未发生为0；该敏感性不声称恢复了完整真实行为时长。

## 同折比较

外层5折expID完整留出，与supplement/shared_outer_folds.csv完全相同；内层3折seed=20261143。
训练总体均值与训练声型均值分别提供发生率、正值条件均值及总体均值。某声型训练中没有正值时，条件预测借用训练集正值总体均值以完成评分，发生率仍为0；此为明确的池化回退，不能说该声型已识别条件强度。代表表只要整个声型没有该行为，条件均值均留空并标conditional_not_identified。

新两部分模型用logistic发生部；正次数减一后用Poisson准似然估计均值1+exp(xβ)，不是声称正次数服从零截断Poisson分布。正时长/60用fractional-logit。协变量基准为情境、声型、Distance/100、log(N/8)、log(1+基线叫声)。callslopes再加入三自然声各自的Distance/100与log(N/8)偏离斜率。两部分共享候选惩罚0.1/1/10，截距惩罚0.01。每个候选在内层按全部播放总体MSE选罚；selected_inner进一步在两个均值基线与两种结构之间按内层MSE选择。阳性RMSE/MAE是外层另外报告的条件性能，没有用测试阳性误差反向调参。

legacy_fixed是旧模型的明确冻结配置对照：时间发生部冻结为抬头/发声有早期声型项、接近无该项、λ=1；正次数分别冻结ZTP和ZTNB、时长沿旧fractional模型。每外折均只用训练数据重拟合发生和强度参数，绝不导入全数据概率或系数。旧配置历史上见过同一数据，故仅为条件于既有设定的诊断基线，不称旧完整选模流程的无偏成绩。净增数原来没有强度模型，所以不虚构其legacy对照。

## 评分与区间

全部播放评分用预测无条件均值q×m+对照真实0或正值；阳性记录评分只在Y>0的测试记录上用m+，每项均报告原单位RMSE与MAE。不同测量的秒与次不合并成一个总分。5000次整对bootstrap同时重抽所有模型固定OOF记录，差值为候选减基准，负值较好；区间不含重训练/再选模、音轨或新海浪录音不确定性，多候选比较为未校正探索性结果。

最终全数据仍只通过内层分数选择模型与惩罚。36代表条件固定8只和播放前0声，按情境、声型、50/100/150米分别报告，支持计数含基线0和8只精确匹配列。200次整对重拟合固定已选结构与惩罚，每个draw同时算发生概率、条件均值与无条件均值，后者有自己的区间，不借用条件区间。所有六测量共用同一组draw，bootstrap_predictions.npz可复算。

输出scores.csv和paired_differences.csv回答是否比简单均值更有用；selected_representative.csv给出216行（其中3主测量108行，另108为净增和时长编码敏感性）。新模型的成绩和推荐不能仅凭拟合收敛或验收项数判定。

## 本次选择

| field                   | selected_model    |   lambda |   full_inner_mse |
|:------------------------|:------------------|---------:|-----------------:|
| VocalNcalls             | hurdle_shared     |        1 |          5.03437 |
| HeadsUpDuration         | hurdle_callslopes |        1 |        146.44    |
| ApproachDuration        | hurdle_callslopes |        1 |        127.214   |
| VocalRelNCalls          | hurdle_shared     |        1 |          4.04423 |
| HeadsUpDuration_capped  | hurdle_callslopes |        1 |        144.34    |
| ApproachDuration_capped | hurdle_callslopes |        1 |        100.714   |

## 主测量全部播放折外误差

| field            | population   | model                 |   n |     rmse |     mae |
|:-----------------|:-------------|:----------------------|----:|---------:|--------:|
| VocalNcalls      | all          | hurdle_callslopes     | 278 |  2.24819 | 1.19203 |
| VocalNcalls      | all          | hurdle_shared         | 278 |  2.20934 | 1.12612 |
| VocalNcalls      | all          | legacy_fixed_ztnb     | 278 |  2.20197 | 1.12588 |
| VocalNcalls      | all          | legacy_fixed_ztp      | 278 |  2.21919 | 1.13128 |
| VocalNcalls      | all          | selected_inner        | 278 |  2.28775 | 1.21318 |
| VocalNcalls      | all          | stimulus_mean         | 278 |  2.32848 | 1.26771 |
| VocalNcalls      | all          | train_mean            | 278 |  2.51182 | 1.62745 |
| HeadsUpDuration  | all          | hurdle_callslopes     | 278 | 11.4497  | 7.26507 |
| HeadsUpDuration  | all          | hurdle_shared         | 278 | 11.3293  | 7.26082 |
| HeadsUpDuration  | all          | legacy_fixed_duration | 278 | 11.272   | 7.32791 |
| HeadsUpDuration  | all          | selected_inner        | 278 | 11.6259  | 7.26413 |
| HeadsUpDuration  | all          | stimulus_mean         | 278 | 12.0275  | 7.68325 |
| HeadsUpDuration  | all          | train_mean            | 278 | 12.7822  | 8.90715 |
| ApproachDuration | all          | hurdle_callslopes     | 278 | 12.2152  | 5.51789 |
| ApproachDuration | all          | hurdle_shared         | 278 | 11.9799  | 5.7711  |
| ApproachDuration | all          | legacy_fixed_duration | 278 | 11.7479  | 5.68598 |
| ApproachDuration | all          | selected_inner        | 278 | 12.0567  | 5.53658 |
| ApproachDuration | all          | stimulus_mean         | 278 | 11.2476  | 5.31694 |
| ApproachDuration | all          | train_mean            | 278 | 11.5668  | 5.83072 |

## 主测量相对声型均值的RMSE差

| field            | population   | model                 | reference     | metric   |   difference |        low |       high |   bootstrap |
|:-----------------|:-------------|:----------------------|:--------------|:---------|-------------:|-----------:|-----------:|------------:|
| VocalNcalls      | all          | hurdle_callslopes     | stimulus_mean | rmse     |   -0.0802851 | -0.262797  |  0.132023  |        5000 |
| VocalNcalls      | all          | hurdle_shared         | stimulus_mean | rmse     |   -0.119132  | -0.342707  |  0.114042  |        5000 |
| VocalNcalls      | all          | legacy_fixed_ztnb     | stimulus_mean | rmse     |   -0.126505  | -0.36743   |  0.128721  |        5000 |
| VocalNcalls      | all          | legacy_fixed_ztp      | stimulus_mean | rmse     |   -0.109285  | -0.339695  |  0.144796  |        5000 |
| VocalNcalls      | all          | selected_inner        | stimulus_mean | rmse     |   -0.0407272 | -0.26129   |  0.191655  |        5000 |
| VocalNcalls      | all          | stimulus_mean         | stimulus_mean | rmse     |    0         |  0         |  0         |        5000 |
| VocalNcalls      | all          | train_mean            | stimulus_mean | rmse     |    0.183344  |  0.0987201 |  0.266952  |        5000 |
| HeadsUpDuration  | all          | hurdle_callslopes     | stimulus_mean | rmse     |   -0.577857  | -1.50612   |  0.384315  |        5000 |
| HeadsUpDuration  | all          | hurdle_shared         | stimulus_mean | rmse     |   -0.698249  | -1.36282   | -0.0486823 |        5000 |
| HeadsUpDuration  | all          | legacy_fixed_duration | stimulus_mean | rmse     |   -0.755542  | -1.45941   | -0.0915737 |        5000 |
| HeadsUpDuration  | all          | selected_inner        | stimulus_mean | rmse     |   -0.401631  | -1.37216   |  0.58438   |        5000 |
| HeadsUpDuration  | all          | stimulus_mean         | stimulus_mean | rmse     |    0         |  0         |  0         |        5000 |
| HeadsUpDuration  | all          | train_mean            | stimulus_mean | rmse     |    0.754645  |  0.22433   |  1.22321   |        5000 |
| ApproachDuration | all          | hurdle_callslopes     | stimulus_mean | rmse     |    0.967656  |  0.193251  |  1.82572   |        5000 |
| ApproachDuration | all          | hurdle_shared         | stimulus_mean | rmse     |    0.73232   |  0.284116  |  1.12986   |        5000 |
| ApproachDuration | all          | legacy_fixed_duration | stimulus_mean | rmse     |    0.500355  |  0.0443873 |  0.945162  |        5000 |
| ApproachDuration | all          | selected_inner        | stimulus_mean | rmse     |    0.809102  |  0.128617  |  1.6851    |        5000 |
| ApproachDuration | all          | stimulus_mean         | stimulus_mean | rmse     |    0         |  0         |  0         |        5000 |
| ApproachDuration | all          | train_mean            | stimulus_mean | rmse     |    0.319281  | -0.197499  |  0.726027  |        5000 |
