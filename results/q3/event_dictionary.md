# 第3问事件字典与审计约定

出处：题面第3页规定三行为组合和代表群体；题源表1及方法规定播放开始后60秒、群体第一只的启动时间；下面派生规则为本队选择，经Data02实测核对。原始CSV从不覆盖。

|字段|定义|
|---|---|
|row_id / csv_line|0起始数据行号 / 含表头CSV原始行号（row_id+2）|
|h|HeadsUpYesNo==1；全部68条事件有启动时间，其中9条为真实记录的0秒|
|v_any|VocalNcalls>0；主口径“播放后叫过”，85条全部有首声时间|
|v_original|VocalYesNo==1；逐行等于VocalNcalls>VocalNcallsBefore，81条；首声时间不能解释为净增启动时间|
|a_flag|ApproachYesNo==1；主接近口径23条|
|a_time|ApproachLatency非空；接近敏感性28条|
|state_main|4h+2v_any+a_flag，整数0–7，位顺序固定抬头/发声/接近|
|state_original|4h+2v_original+a_flag|
|state_time|4h+2v_any+a_time|
|state_*_bits|保存000–111的文本标签；读CSV应指定字符串避免去掉前导0|
|response_main / original / time|对应state>0；三行为的并集，无须假设先后次序|
|event_heads / vocal / approach / any|主口径事件标志|
|time_heads / vocal / approach|事件存在时取对应原始Latency；无事件取60并配event=0（右删失）|
|time_any|三种有效主口径启动时间的最小值；三种皆无时60且event_any=0|
|time_any_time|用a_time代替a_flag后的最早启动时间敏感性|
|pair_track / pair_calltype|同expID自然声的PlaybackTrack / CallType，同时赋给该对对照行|
|conflict_vocal_definition|v_any与v_original不同的4条，保留两套口径|
|conflict_approach_flag_time|a_flag与a_time不同的5条，原始duration均为0，不能擅自改写|
|zero_heads_latency|9条零秒抬头，保留事件，不能编码为未响应|

**观测支持**：`support_exact_distance_n`及`observed_distance_*`只匹配声型、情境、距离，混合实际群体规模与基线发声；`support_exact_distance_group_n`另匹配Npenguins；`support_exact_all_predictors_n`还匹配表内基线发声数。不可把按距离汇总的零响应当成8只、基线0的精确观测结论。`observed_zero`指有试验且计数0；`no_sample`指该距离完全无试验。区间内但无该点样本是模型插值，超出声型×情境的距离或规模范围明确标外推。范围内也不代表多变量联合支持充足。

**重复结构**：expID是本研究识别同一实验群体的编号，不能证明不同expID之间绝无同一只企鹅。按expID重抽样保留同群体自然声与对照的关联；重复自然音轨和日期依赖未被该区间覆盖。自然音轨敏感性可按pair_track将其所有expID连同配对对照一并留出。单一海浪轨道无法估计新海浪录音之间的方差。

**持续时间**：题源定义为群体首只开始到末只结束的时间跨度，并非每只企鹅的平均时长。3条抬头及7条接近出现Latency+Duration>60，且Duration都为60。保留原始值，60视作上限/编码不清，另可截为min(Duration,60-Latency)作敏感性；不把它自动解释为恰好60秒的未截断事件。

**总体配对推断**：paired_comparisons.csv中差值是自然声率减对照率，95%百分位区间来自20000次整对重抽样，未调整90对距离变化和2对规模变化。McNemar精确检验基于不一致对；分层检验是探索性未作多重校正，正文应以效应及模型调整比较为主。
