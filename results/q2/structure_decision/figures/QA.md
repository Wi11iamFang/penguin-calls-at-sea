# 图件复核

两图均为180 mm宽的Python/matplotlib单面板，PDF/SVG文字可编辑，PNG为600 dpi。单面板无需跨面板对齐，各自alignment记录标为不适用。

| 图 | PDF最小字体 | 自动碰撞FAIL/WARN | 目视复核 |
|---|---:|---:|---|
| compression_effect | 7 pt | 0 / 0 | 四个预设对象均保留，区间完整、零线与容忍线可区分，标注无裁切 |
| envelope_requirement | 7 pt | 0 / 0 | 图例、坐标与线型可辨，不可达严格要求曲线断开，条件曲线与M7包络分清 |

源代码检查无FAIL；唯一WARN为没有TIFF。本轮约定交付PDF/SVG及PNG预览，不是期刊投稿栅格包，因此无需增加TIFF。

图1的四个比较对象在计算前固定，control单独成绩和其他模型对比完整保存在数值表。图2仅显示等权三条代表规则以保证可读性，全部十个候选与三档门槛保留在decision数值表。没有删除不利的观察、填造独立声样或绘制未经估计的生物学置信带。

检查记录为同目录的 `source_audit.json`、两份 `*.text_audit.json` 和 `*.collision.json`；每张图的源数据为对应 `*_source.csv`。修订绘图后应重新渲染并运行字体、碰撞检查。
