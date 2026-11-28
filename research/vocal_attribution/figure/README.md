# 同源声谱与8.9秒画面对照

[PNG](spectrum_frame_8p9s.png) · [PDF](spectrum_frame_8p9s.pdf) · [SVG](spectrum_frame_8p9s.svg) · [来源与许可](provenance.json)

左板为同源PCM在8.6–9.4秒、0–3 kHz内的声谱，白虚线标记8.900秒；右板为原帧267（零基，30 fps）的既定水面裁区。本图展示已有弱谐波候选与画面的时间对应，**不确定声源、发声个体或行为反应归属**，也不把原片字幕当作独立行为证据。声画物理偏移尚未独立校准。

## 复算

本目录可以单独复制到另一台机器，不依赖项目其他模块或个人技能目录。采用Python 3.12及[固定依赖](requirements.txt)，系统须有Microsoft YaHei、Noto Sans CJK SC或SimHei之一；未提供字体文件。字体不可用时程序明确中止。

```bash
python -m pip install -r requirements.txt
python reproduce.py
python reproduce.py --verify
```

也可从仓库根目录运行`python research/vocal_attribution/figure/reproduce.py`。程序重新计算声谱、导出三种图格式和压缩数值表，再生成[运行清单](run_manifest.json)；`--verify`只核对已生成文件与输入哈希。字体或绘图库不同可能改变图片字节，清单分别报告图件和数值是否匹配已审阅版本，不能把旧PDF审计套用于不同输出。

## 本包恰好包含什么

- [音频上下文](assets/pcm_context_411776_452224.wav)：48 kHz、16 bit、双声道，共40,448个采样帧（0.842667秒）；从已解码完整PCM截取零基半开区间`[411776,452224)`，原视频起点为`411776/48000 = 8.5786666667`秒。可见区间8.6–9.4秒两侧各保留1024采样帧，仅供边缘STFT计算，无裁片补零、重采样、淡入淡出或逐段增益调整。
- [原像素水面ROI](assets/frame_267_water_roi.png)：462×216像素，原1920×1080帧中的半开矩形`[710,432,1172,648)`；打包时已与原帧对应裁区逐像素核对。字幕位于裁区之外，没有擦字、补图、锐化、稳定或亮度修改。显示保持原比例并使用最近邻插值；本排版约163原生ppi，放大不增加个体细节。
- [声谱数值](spectrogram_source.csv.gz)：解压后与原已审阅CSV相同，保留STFT窗中心、频率和双声道平均PSD；窗上下文与可见裁区分别记录，不含新事件标签。

谱参数保持Hann窗1024点、步长128点、频率间隔46.875 Hz、不去趋势。先分别计算两声道PSD，再算术平均；PCM除以32768仅转换到满幅单位。色阶固定−120至−30 dB re 1 FS²/Hz，**不是声压级dB SPL**。计算保留至3050 Hz用于边缘显示，坐标范围仍为0–3 kHz。

## 原始来源及使用说明

Thiebault et al. (2026), Supplementary 2, *African penguins sea-surface vocalisations and playback experiment at sea*, [Zenodo记录](https://zenodo.org/records/21376649)，[原始视频](https://zenodo.org/records/21376649/files/Supplementary2_Video_recordings_of_a_playback_experiment.mp4?download=1)，许可为[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本图的修改为声谱重绘和明确ROI裁切，转载时请保留来源、许可和修改说明。

原视频SHA-256、原尺寸解码帧PNG的SHA-256、完整解码PCM的SHA-256、两份已打包源材料的哈希、PTS与时间基准均在[provenance.json](provenance.json)。为保持最小体积，本包不重复收录完整视频、完整PCM或1920×1080帧；它们的来源身份与本图源材料分开记录。

## 已完成的检查

正式位置的重复运行保持PNG、PDF、SVG及解压数值表与已定稿版本逐字节一致。导出器自带两主面板渲染后边缘、尺寸与标题锚点检查，容差1.5 pt；色标作为说明子轴单列。已审阅PDF最低字号7.1 pt，严格碰撞检查0 FAIL、0 WARN；已逐板及整图目视。审计记录在[qa/](qa/)，其适用PDF哈希另有记录。独立复算无需审计工具；改变字体或输出后应重新目视检查。

仓库主文引用路径：`research/vocal_attribution/figure/spectrum_frame_8p9s.png`。
