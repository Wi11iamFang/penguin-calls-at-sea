# 第3问联合概率交互补充实验

本轮与原分析使用相同Data02、同主事件（播放后叫过并调整基线）和8状态，未拿参考论文不同定义下的1.094作性能基准。三阶关联是HVA的状态依赖，不是声型×情境协变量交互，两种复杂度分别检验。

## 候选与统一验证

- `additive_pair`：原两两行为关联＋协变量主效应。
- `natural_context_pair`：增加自然声/对照×两个非基准情境。
- `call_slopes_pair`：增加三类自然声各自的对数距离及规模斜率。
- `context_slopes_pair`：前两组协变量交互并存。
- `additive_triple`：主效应协变量＋三阶HVA行为关联。
- `natural_context_triple`：自然声×情境＋三阶HVA行为关联。

基础协变量为截距、情境、声型、log(距离/50)、log(群体/8)、log(1+播放前叫声数)。截距惩罚权重0.05，其余主效应及所有交互为1；总负对数似然加λ/2倍加权参数平方，λ候选0.1、1、10。新增交互统一使用基准尺度；不因看到测试成绩改缩放。

外5折、内3折按supplement_common分组；每个候选内选λ，selected_inner再按训练内分数选择候选。全数据5折仅用于最终拟合选择。每个音轨验证折同时带上完整实验对和配对对照，内层同样按音轨分组。冻结折外损失差的区间按配对或音轨簇5000次重抽样；自然声侧和对照侧单列，防止容易预测的对照掩盖自然声误差。

基础additive_pair在三个固定λ下与原q3.joint.Joint的全数据预测精确一致。其新外折成绩可能与历史成绩略有差别，因为本轮全部候选统一使用新协议的内层随机种子；这不是实现变更。

## 实跑评分

| validation   | model                  | population   |   n |     nll |   brier8 |
|:-------------|:-----------------------|:-------------|----:|--------:|---------:|
| pair         | additive_pair          | all          | 278 | 1.10663 |  0.49610 |
| pair         | additive_pair          | natural      | 139 | 1.68330 |  0.74736 |
| pair         | additive_pair          | control      | 139 | 0.52995 |  0.24484 |
| pair         | natural_context_pair   | all          | 278 | 1.10013 |  0.49144 |
| pair         | natural_context_pair   | natural      | 139 | 1.68432 |  0.74457 |
| pair         | natural_context_pair   | control      | 139 | 0.51594 |  0.23831 |
| pair         | call_slopes_pair       | all          | 278 | 1.13826 |  0.49572 |
| pair         | call_slopes_pair       | natural      | 139 | 1.74562 |  0.75017 |
| pair         | call_slopes_pair       | control      | 139 | 0.53090 |  0.24127 |
| pair         | context_slopes_pair    | all          | 278 | 1.13534 |  0.49408 |
| pair         | context_slopes_pair    | natural      | 139 | 1.75028 |  0.74943 |
| pair         | context_slopes_pair    | control      | 139 | 0.52040 |  0.23874 |
| pair         | additive_triple        | all          | 278 | 1.11765 |  0.49737 |
| pair         | additive_triple        | natural      | 139 | 1.69799 |  0.74679 |
| pair         | additive_triple        | control      | 139 | 0.53731 |  0.24795 |
| pair         | natural_context_triple | all          | 278 | 1.10224 |  0.49155 |
| pair         | natural_context_triple | natural      | 139 | 1.68899 |  0.74485 |
| pair         | natural_context_triple | control      | 139 | 0.51549 |  0.23826 |
| pair         | selected_inner         | all          | 278 | 1.13078 |  0.49950 |
| pair         | selected_inner         | natural      | 139 | 1.74156 |  0.75932 |
| pair         | selected_inner         | control      | 139 | 0.52001 |  0.23968 |
| track        | additive_pair          | all          | 278 | 1.10717 |  0.49944 |
| track        | additive_pair          | natural      | 139 | 1.65302 |  0.73940 |
| track        | additive_pair          | control      | 139 | 0.56131 |  0.25948 |
| track        | natural_context_pair   | all          | 278 | 1.10022 |  0.49377 |
| track        | natural_context_pair   | natural      | 139 | 1.65359 |  0.73578 |
| track        | natural_context_pair   | control      | 139 | 0.54684 |  0.25177 |
| track        | call_slopes_pair       | all          | 278 | 1.13980 |  0.50144 |
| track        | call_slopes_pair       | natural      | 139 | 1.70727 |  0.74579 |
| track        | call_slopes_pair       | control      | 139 | 0.57233 |  0.25710 |
| track        | context_slopes_pair    | all          | 278 | 1.13416 |  0.49979 |
| track        | context_slopes_pair    | natural      | 139 | 1.70737 |  0.74538 |
| track        | context_slopes_pair    | control      | 139 | 0.56094 |  0.25421 |
| track        | additive_triple        | all          | 278 | 1.11069 |  0.49792 |
| track        | additive_triple        | natural      | 139 | 1.66267 |  0.73583 |
| track        | additive_triple        | control      | 139 | 0.55871 |  0.26002 |
| track        | natural_context_triple | all          | 278 | 1.10608 |  0.49253 |
| track        | natural_context_triple | natural      | 139 | 1.67001 |  0.73444 |
| track        | natural_context_triple | control      | 139 | 0.54215 |  0.25062 |
| track        | selected_inner         | all          | 278 | 1.10724 |  0.49515 |
| track        | selected_inner         | natural      | 139 | 1.66553 |  0.73482 |
| track        | selected_inner         | control      | 139 | 0.54895 |  0.25549 |

## 与原结构的配对差

| model                  |   difference |      low |    high |
|:-----------------------|-------------:|---------:|--------:|
| natural_context_pair   |     -0.00650 | -0.02150 | 0.00858 |
| call_slopes_pair       |      0.03163 | -0.00421 | 0.06898 |
| context_slopes_pair    |      0.02872 | -0.01019 | 0.06847 |
| additive_triple        |      0.01102 | -0.00450 | 0.03111 |
| natural_context_triple |     -0.00439 | -0.01920 | 0.01014 |
| selected_inner         |      0.02416 | -0.00189 | 0.05184 |

全数据训练内选择为 **natural_context_pair，λ=1.0**。选中最终候选不意味着其改善已获确定性支持；应首先查看selected_inner的折外成绩及配对差区间。所有候选比较为探索性，没有多重比较校正。

## 预测与限制

joint_representative.csv保留36条件、q4_conditional_probabilities.csv保留480条件，与旧输出字段兼容，但独立存于supplement/joint，不自动覆盖原表。baseline=0、N=8；距离或群体外推、有试验零事件和无精确条件样本沿用原审计标记。bootstrap固定选中结构与λ，分别300实验对和300自然音轨簇重拟合；每簇带上成对海浪。单一海浪录音不可能提供海浪录音之间方差，也未识别未知重复企鹅个体。

新模型的original_vocal_probabilities.csv与approach_time_probabilities.csv分别重调参、重拟合，保留原净增发声和信接近计时敏感性；这包含定义变化引发重新选模的变化，不是定义的固定模型净效应。另交付*_fixed_structure_representative.csv，固定主事件选出的结构和λ，只改变事件定义重新估计参数；summary.json按selection_scope明确区分两类。曲线条件变化可由交互支持，但因非随机距离、规模及少量阳性，不能据此断言声型的特异生态功能。依赖同一份数据反复比较带来选择不确定性；本文保留全部候选和负结果。
