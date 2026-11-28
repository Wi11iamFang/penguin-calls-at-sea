# Q2主线的达标份额升级

2026-11-28。目标：维持原预测能力，增强可解析性与可信证据。M7/M4、三档相关门槛、评分和半径未替换；新增份额层自动接入主融合计算和报告。

- before_manifest.json保护39份既有数值文件与原始输入身份。
- full_pipeline_check.json记录scratch完整重跑与31份旧顶层CSV、拟合参数一致；verification.json进一步核对7份旧叙事表和其他保护文件。
- retention_run_manifest.json来自本轮scratch完整重跑，明确注明实际运行范围。旧fusion/run_manifest.json保留其历史身份；新层没有冒充原先已经完成的分析。
- verification.json由q2.validate_retention独立计算，确认39份生产文件字节不变、189行直接计数一致和主报告链接可解析。

主结果入口：../fusion/comparison_retention.csv。对每个声型、表征、实测距离、相关门槛，报告均值、通过数、有效数、缺失数、有效份额与计划300位置的完成界。该份额不是动物识别率；上下界不是置信区间。没有定义新的80%默认门槛或拟合新的连续可靠半径。

本轮63项测试通过（包含6项新增生产份额测试）。完整主融合流程在scratch重新执行，旧生产数值不覆盖；新增表及主报告已晋入正常输出目录。

复核命令：

    python -m q2.validate_retention --data-dir ORIGINAL_DATE --scratch scratch/retention_fullrun

要在新检出中重建scratch验证目录，先运行：

    python -m q2 --data-dir ORIGINAL_DATE --out scratch/retention_fullrun
    python -m q2.report --out scratch/retention_fullrun --review scratch/retention_fullrun/review_q2.md --statement scratch/retention_fullrun/statement.md

平时按Q2 README的正常入口运行即可生成新份额表；这里的scratch用于证明升级没有改变原能力。
