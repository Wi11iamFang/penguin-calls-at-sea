# 声学替代的接近预测探索

当前项目已按用户选择将声学 `acoustic` 纳入main，作为第二问连接接近行为的结构主线；[当前采用范围](../../../q2/ADOPTION.md)与原验证结论分开记录。默认主线入口为 `python -m q2.research.approach_mainline`，导出到[独立主线目录](../acoustic_mainline/README.md)；本目录继续保留原四候选与两个率参照的验证证据，不改写评分。

本目录检验冻结声学结构在 `ApproachYesNo` 接近事件上的预测作用。先读[用户报告](../../../q2/research/ACOUSTIC_APPROACH_REPORT.md)，方法边界与成功标准见[计算前约定](../../../q2/research/ACOUSTIC_APPROACH_PROTOCOL.md)，数值与来源检查见[独立验收](verification.json)。

四个结构候选与两个训练内概率参照使用相同留出行。`pair`、`track` 分别记录整实验对、整自然音轨的折外预测、训练内调参、系数、评分与成簇差值；汇总文件保留自然声、海浪和全部刺激三个对象。

本轮只检验接近是否发生，不改变接近时间/时长口径，不覆盖Q3八格联合模型或Q4条件半径。旧净增回叫实验保持为另一终点的历史研究。

```powershell
python -m q2.research.acoustic_approach --validation both
python -m q2.research.validate_acoustic_approach
python -m unittest q2.research.test_acoustic_approach -v
```

固定依赖沿用 `q2/requirements.txt`。输入为仓库已保存的公开派生表和M7参数，运行不会修改原数据或已有模型输出。
