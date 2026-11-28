# 原始附件能否对应到具体叫声和实验？

检查表格字段及媒体内部容器后，发现了可追查的候选：两个示例音频保留了叫声区间标记，其长度分别与 Data01 一条记录高度吻合；视频保留的获取日期与 Data02 某一天的16个实验对同日。**这些线索尚未独立确认媒体身份，不能据此给 Data02 增加监督标签。**

本目录归档20份原附件的文件名、大小、SHA-256和必要证据，不复制视频、音频或完整PDF。20份本地文件的MD5均与 [Zenodo v1 文件清单](https://zenodo.org/records/21376649) 一致，核对日期为2026-11-29。Supplementary4在比赛目录中多了文件名分隔下划线，内容校验值相同；两种名称均登记在 [inventory.json](inventory.json)。原研究为 [Contact and recruit](https://ore.eu/article/view/1538)，本次没有扩展其样本身份声明。

## 表格中有哪些键？

| 原附件 | 数量与规模 | 关联及缺失信息 |
|---|---|---|
| Data01 | 1份，108行×11列 | 日期、地点、声型共31种组合，缺少独立录音ID；F02缺84，PulseRate缺54 |
| Data02 | 1份，278行×40列 | 139个expID，每个2行，expID＋Type唯一；28个自然声轨道ID及1个control ID，没有媒体文件或片段时间键 |
| Data03–11 | 9份，各300行×7列 | 列为4至256米，缺少录音／实验ID；18,900个单元中缺1,350个 |
| Code1–2 | 2份R脚本 | 原作者的回放与传播分析代码 |
| Supplementary1、3、4 | 3份PDF | 群规模、回放模型与传播估计的说明 |
| Supplementary2、5 | 1份MP4、3份WAV | 示例媒体；容器内部证据见下文 |

同声型的三种传播表征，缺失掩码逐格相同；这可以提示共同记录结构，但不能代替录音ID。Data02的潜伏期空值不能一律按测量缺失处理：确认接近只有23次，非空接近时间有28次，5条口径冲突仍需保留。这里的28条自然音轨是**表内唯一ID计数**，不能混同原文对所用叫声数量的描述。

完整列名、缺失数及轨道计数见 [evidence.json](evidence.json) 的 `csv`。原 Code1 第16、24行分别报告实验对和轨道ID；Code2第14、20、22行可定位300行堆叠、删NA和按距离取均值。Supplementary3第4、8页列出29个刺激轨道层级及139个实验层级；Supplementary4第1页给出有效N为190–300。[精确引用与公开链接](references.json)

## 两个音频：长度吻合，身份未确认

完整RIFF解析至三个文件末尾。三份音频都有BEXT，flat和mod还保留`LBL `标记；没有LIST/INFO或iXML/ID3块。当前文件为12kHz单声道，BEXT历史却记为44.1kHz双声道，且日期为2008-01-01，不能将这些历史字段直接当作表内采集日期。

| 示例音频 | 内部标记区间 | 标记长度 | Data01候选，行号含表头 | 长度差 |
|---|---|---:|---|---:|
| flat | 0.2708321–0.7893333秒 | 0.5185012秒 | 第51行，09/06/2022、FalseBay、flat | 约1.2微秒 |
| modulated | 0.2699203–0.7770004秒 | 0.5070801秒 | 第46行，09/06/2022、FalseBay、mod | 约19.9微秒 |

同声型中，1毫秒内各只有一个候选。但本次只有已有标记长度与声型相符，尚缺原始录音键或独立特征确认；也没有证明它们对应Data02中的哪条播放轨道。two-voice文件没有LBL，不能借用另外两份的标记边界。机器可读候选位于 `wav_duration_candidates`，均明确记录 `identity_confirmed=false`。

## 视频：获取日期是筛查线索

MP4的`mvhd`创建时间及Windows `System.DateAcquired`均解为 **2022-06-25 08:25:10**。DateAcquired表示文件／媒体的获取日期，并非经验证的拍摄日期。[微软属性定义](https://learn.microsoft.com/en-us/windows/win32/properties/props-system-dateacquired)

如果该日期确实对应拍摄日，Data02可以缩至25/06/2022的16个实验对：105、107–120、122。两处相同时间可能由同一历史字段复制，不能算两项独立身份确认；时区和字段保留过程也未获验证。视频、音频轨的媒体创建时间另为2023-02-08，进一步提示媒体曾经历处理。

容器`ilst`为空，没有XMP标记；内部track_id为1和2，是媒体轨ID。此次未找到显式expID、PlaybackTrack或原始片段名。`evidence.json`保留必要的容器字节偏移、日期解码值及16个候选条件，已去除原机器路径、原始二进制元数据和无关UUID内容。

## 核验与复算

在仓库根目录执行，Python 3.11或更新版本即可，无需额外依赖：

```powershell
python research/vocal_attribution/source/audit_local.py
```

默认只校验 [archive_manifest.json](archive_manifest.json) 登记的源码、证据、清单及引用，不读取外部原件。提供外部原题`date`目录后，程序校验20份原件SHA-256，并重新生成表格／媒体证据与归档逐项比较：

```powershell
python research/vocal_attribution/source/audit_local.py --data-dir "../original-data/date"
```

该命令只读输入和归档，不联网、不解码音视频、不标注、不拟合，也不覆盖结果。原件不一致时明确失败。PDF页码为已核对的引用位置；复算检查其整文件哈希，不重新提取全文。此次波形筛查或回放来源判断不属于本目录的元数据证据。
