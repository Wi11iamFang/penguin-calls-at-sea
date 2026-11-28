# Q2线索整合的净增回叫验证

以冻结的M7传播曲线为输入，在另一个数据集Data02上比较有限补偿与少量任务权重。目标是检验声学结构是否在声型、距离、情境、群体规模和播放前活跃度之外，提供净增回叫的预测增量。

先读 [执行协议](FUNCTIONAL_PROTOCOL.md) 与 [证据与参数归属](EVIDENCE.md)。候选、选择规则与采用条件先固定；本轮使用已经看过的历史数据，属于探索性验证。

## 运行

从仓库根目录，使用Q2已有环境与 q2/requirements.txt 中的依赖：

    python -m q2.research.functional
    python -m unittest q2.research.test_functional -v

默认读取 data/behavior_inputs.csv 及 results/q2/fusion/fitted_parameters.json，结果写 results/q2/functional。CLI支持 --data、--curves、--out、--bootstrap 和 --validation pair|track|both。输入列选取快照的来源与哈希见 [data/source.json](data/source.json)。不依赖外部工作目录或未提交Q3代码。

## 实验顺序

1. 冻结M7与共享行为基准，核查终点、配对、音轨与距离支持。
2. 等权比较mean、geometric、rho=-2与min；全部选择和惩罚在训练内完成。
3. 加入谱主导及时间线索主导两个预定权重，再完整内选。
4. 用整对与整自然音轨两种留出方式比较，并单列自然声子集。
5. 按协议判断采用、保留为对照或停止，不只挑最好看的一个折外分数。

固定候选的得分可以解释发生了什么；selected_compensation与selected_weights评估的是完整选择流程。二者不能互相替代。报告、逐条预测与运行清单将置于 results/q2/functional。

## 本轮结论

[中文结果报告](REPORT.md)：新选择流程未通过主要采用条件，保留当前Q2整合。[独立验收](../../results/q2/functional/validation.json)重算了折外成绩、区间和预处理；事后简单参照独立标记。该结论不依据某一个固定候选最好看的音轨成绩。


## 与 sevencheck 的直接对照

[结构、成绩及解释价值](SEVENCHECK_COMPARISON.md)区分原归档分数与相同协议比较；补算入口为 python -m q2.research.compare_sevencheck。结果在results/q2/comparison_sevencheck，不纳入原候选选择或改写冻结采用条件。


## 广度回读后的拟合微调与分布检查

[微调结果及信息遗漏](MICRO_REPORT.md)：直接拟合均值与固定稳健损失均未胜原M7；新增原始比较达标份额，解释均值过线与保持稳定性的区别。入口为 python -m q2.research.micro_fit，可选 --raw-dir 读取哈希锁定的Data03—11。没有替换生产模型或将新描述对象称为预测精度提升。
