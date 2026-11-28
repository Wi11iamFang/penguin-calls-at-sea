# 如何复核第8.9秒的弱声

在原视频时间约8.8–9.1秒，两次仅看声谱的判读都定位到较弱的周期性成分。能否把它算作群体发声还取决于声源。下面给出各次读图看到的信息、已经封存的回答和可检查的输入。素材来自 Thiebault 等的 Supplementary 2；截帧、裁区、谱图和匿名窗口是本研究的派生材料。[原始视频](https://zenodo.org/records/21376649/files/Supplementary2_Video_recordings_of_a_playback_experiment.mp4?download=1) · [数据与许可](https://doi.org/10.5281/zenodo.21376649) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

| 步骤 | 模型、输入和任务 | 留存的读数 |
|---|---|---|
| 全片候选定位 | GPT-6.1 Terra，medium。全片每0.5秒读帧，四个短窗按0.1秒复核，同时读波形和声谱。画面文字另列，原片时钟与播放后潜伏期分开记录。 | [原始事件记录](terra_session.json)，其中帧号从0起，谱图片段名为该次判读的原文件名 |
| 全片声谱盲筛 | 全新上下文中的 GPT-6.1 Terra，medium。只给九张连续的波形／声谱图，隐藏画面、字幕、其他判读及行为标签。要求定位显著与较弱结构、报告不能归属的声音。 | [九张输入](terra_spectra/) · [锁定答复](terra_spectra.md) |
| Astra 首遍检查 | GPT-6.2 Astra，high。最初只裁去画面底部，天空中的 `RESPONSE` 仍可见。该轮视觉记录用于追踪失盲原因，排除于正式盲评。 | [首次失盲的原始说明](excluded_visual_pass.json) |
| 重新盲评 | 全新上下文中的 GPT-6.2 Astra，high。先看五张同长0.8秒的匿名声谱，对每张给出相对时间、形态与归属把握；保存后才看两个无字的2秒水面窗口，每窗按0.1秒采样。要求给出可核验的动作以及相容的其他解释。盲读期间不提供时间键、Terra结论或原文。 | [17张实际输入](blind_inputs/) · [先封存的声谱读数](astra_audio.json) · [后封存的视觉读数](astra_video.json) · [解盲键与原图哈希](window_key.json) |

统一用成片起点作为0秒，视频为30帧/秒。本例所用模型依据**图片中的声谱和波形**判读声音。谱图中的能量经过可视化，独立听音与声源定位需要其他证据。两个模型共用同一份录音；两者间的时间接近只衡量这一个候选能否被再次找到。首遍 Terra 全片候选是后续短窗口的选取依据，因此这些回放不能用作随机留出的精度评估。

### 读者可以亲自复核的材料

各阶段允许查看的输入和封存次序见[任务指令摘要](PROMPTS.md)。

- 同一段声谱在盲包中编号为 I，长度0.8秒。Astra 给出片内约0.19–0.48秒，解盲时加上窗口起点8.60秒。其他窗口包括三个相似的较强信号和一个背景样比较窗，各图用同一显示尺度。原资料未提供这些窗口的独立声源真值。[I窗声谱](blind_inputs/I.png) · [全部窗口换算表](decoded_intervals.csv) · [原音短窗](weak_window.wav)
- 在19秒一带，两个头样轮廓先后显露，抬头、浮出和波面遮挡都与像素相容。摄像机运动也限制了从画面位移判定向声源接近。正式状态记为待定；原作者的叠字作为视频内容单列。[连续局部帧](blind_inputs/W1r.png) · [8.9秒带叠字的原帧267](frame_0267.png)
- 拿三个示例WAV与视频音轨做时移、增益归一的波形筛查，180–2400 Hz内最大绝对相关约0.175；调制型示例在两个声道的峰值位置不同。使用flat/mod自身标记区间，双声型用整段。声道、传播和播放条件均可改变相似度。这里缺少已知同源的现场录音来标定识别阈值。[六项波形筛查](waveform_screen.csv) · [复算代码](check_waveforms.py) · [三份WAV的来源与区间标记](../source/README.md)

### 复核或重建

在仓库根目录运行 `python research/vocal_attribution/review/prepare_inputs.py`，可核对归档读数、素材哈希及匿名窗口到原片时间的换算。[代码](prepare_inputs.py) · [归档清单](review_manifest.json)

如需重制图包，准备与[源身份](asset.json)一致的 Supplementary 2、零基编号的1920×1080源帧和相同解码的PCM。公开版本需要原片8.5–10.5与19–21秒的42个帧，文件可命名为 `f000255.png` 等。用常见的本地FFmpeg导出全帧时，可执行 `ffmpeg -i INPUT.mp4 -map 0:v:0 -vsync 0 -start_number 0 frames/f%06d.png`（先建立frames目录）。源视频的软件解码为 FFmpeg 4.3 系列；依赖版本、RGB转换或字体变化可能改变重制图片字节。Windows上原音轨的注册解码方法见[MediaTranscoder脚本](decode_audio.ps1)，传入原MP4及已建空目录的绝对路径。清单包含母PCM的SHA-256。

```powershell
python research/vocal_attribution/review/prepare_inputs.py --movie INPUT.mp4 --frames-dir frames --pcm audio_000_044928.wav --out regenerated
python research/vocal_attribution/review/check_waveforms.py --data-dir ORIGINAL_DATE --pcm audio_000_044928.wav
```

原帧号和匿名区间是既定输入；原始网格标签用Consolas，重制可用 `--font` 指定该字体。用原解码帧、注册PCM和原字体复算时，17张最终盲包输入与归档逐字节一致。上述命令重建或检查实验材料；模型当时给出的判读以封存记录为准。
