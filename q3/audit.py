"""Data02 event audit and paired descriptions; never edits the input CSV.

Run from the repository: python -m q3.audit
The public run(root=None, out=None) writes audit products and returns derived data.
root can be either the repository or the enclosing competition workspace.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

SEED = 20261126
STATE_LABELS = {
    0: "无行为", 1: "仅接近", 2: "仅发声", 3: "发声和接近",
    4: "仅抬头", 5: "抬头和接近", 6: "抬头和发声", 7: "三种行为",
}


DATA02_NAME = "Data02_AfricanPenguins_playbacks_data.csv"


def paths(root=None, out=None):
    root = Path(root).resolve() if root is not None else Path(__file__).resolve().parents[1]
    repo = root if (root / "q3" / "audit.py").is_file() else root / "penguin-calls-at-sea"
    supplied = os.environ.get("Q3_DATA02")
    if supplied:
        source = Path(supplied).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(f"Q3_DATA02 is not a file: {source}")
    else:
        source = repo / "data" / DATA02_NAME
        if not source.is_file():
            source = (repo.parent / "2026 APMCM Problems B&C&D" / "2026 APMCM Problems B&C&D"
                      / "2026 APMCM Problems" / "2026 APMCM Problem C" / "date" / DATA02_NAME)
    return source, Path(out) if out is not None else repo / "results" / "q3"


def load_data(root=None):
    source, _ = paths(root)
    if not source.is_file():
        raise FileNotFoundError(f"Supply --data or set Q3_DATA02 to {DATA02_NAME}.")
    d = pd.read_csv(source, keep_default_na=False, na_values=["", "NA"])
    d.insert(0, "row_id", np.arange(len(d)))
    d.insert(1, "csv_line", np.arange(len(d)) + 2)
    d["h"] = d.HeadsUpYesNo.eq(1).astype(int)
    d["v_any"] = d.VocalNcalls.gt(0).astype(int)
    d["v_original"] = d.VocalYesNo.eq(1).astype(int)
    d["a_flag"] = d.ApproachYesNo.eq(1).astype(int)
    d["a_time"] = d.ApproachLatency.notna().astype(int)
    d["state_main"] = 4 * d.h + 2 * d.v_any + d.a_flag
    d["state_original"] = 4 * d.h + 2 * d.v_original + d.a_flag
    d["state_time"] = 4 * d.h + 2 * d.v_any + d.a_time
    for name in ["main", "original", "time"]:
        d[f"state_{name}_bits"] = d[f"state_{name}"].map(lambda k: f"{k:03b}")
        d[f"response_{name}"] = d[f"state_{name}"].gt(0).astype(int)
    d["conflict_vocal_definition"] = d.v_any.ne(d.v_original)
    d["conflict_approach_flag_time"] = d.a_flag.ne(d.a_time)
    d["zero_heads_latency"] = d.h.eq(1) & d.HeadsUpLatency.eq(0)
    for endpoint, event, latency in [("heads", "h", "HeadsUpLatency"),
                                     ("vocal", "v_any", "VocalLatency"),
                                     ("approach", "a_flag", "ApproachLatency")]:
        d[f"event_{endpoint}"] = d[event]
        d[f"time_{endpoint}"] = d[latency].where(d[event].eq(1), 60.0)
    valid = pd.DataFrame({
        "h": d.HeadsUpLatency.where(d.h.eq(1)),
        "v": d.VocalLatency.where(d.v_any.eq(1)),
        "a": d.ApproachLatency.where(d.a_flag.eq(1)),
    })
    d["event_any"] = d.response_main
    d["time_any"] = valid.min(axis=1).fillna(60.0)
    valid["a"] = d.ApproachLatency.where(d.a_time.eq(1))
    d["event_any_time"] = d.response_time
    d["time_any_time"] = valid.min(axis=1).fillna(60.0)
    natural = d.loc[d.Type.eq("call")].set_index("expID")
    assert natural.index.is_unique
    d["pair_track"] = d.expID.map(natural.PlaybackTrack)
    d["pair_calltype"] = d.expID.map(natural.CallType)
    return d


def support_for_conditions(d, grid):
    """Append observational support to rows of Context/CallType/Distance/Npenguins.

    Counts at the exact distance pool the observed group sizes and baselines;
    they are NOT observations at Npenguins=8. Separate exact-condition counts
    additionally match group size. A baseline-specific count is supplied if the
    grid supplies VocalNcallsBefore.
    """
    rows = []
    for _, r in grid.iterrows():
        g = d.loc[d.Context.eq(r.Context) & d.CallType.eq(r.CallType)]
        gd = g.loc[g.Distance.eq(r.Distance)]
        gn = gd.loc[gd.Npenguins.eq(r.Npenguins)]
        s = {"support_context_call_n": len(g), "support_exact_distance_n": len(gd),
             "support_exact_distance_group_n": len(gn),
             "support_distance_min": g.Distance.min(), "support_distance_max": g.Distance.max(),
             "support_group_min": g.Npenguins.min(), "support_group_max": g.Npenguins.max(),
             "support_natural_tracks": g.PlaybackTrack.nunique()}
        s["distance_extrapolation"] = len(g) == 0 or not g.Distance.min() <= r.Distance <= g.Distance.max()
        s["group_size_extrapolation"] = len(g) == 0 or not g.Npenguins.min() <= r.Npenguins <= g.Npenguins.max()
        if "VocalNcallsBefore" in r:
            s["support_exact_all_predictors_n"] = int(gn.VocalNcallsBefore.eq(r.VocalNcallsBefore).sum())
        for e in ["h", "v_any", "v_original", "a_flag", "a_time", "response_main", "response_original"]:
            s[f"observed_distance_{e}_n"] = int(gd[e].sum())
            s[f"observed_exact_{e}_n"] = int(gn[e].sum())
            s[f"observed_distance_{e}_status"] = ("no_sample" if len(gd) == 0
                else "observed_zero" if not gd[e].any() else "observed_positive")
        for state in range(8):
            s[f"observed_distance_state_{state:03b}_n"] = int(gd.state_main.eq(state).sum())
        s["support_status"] = ";".join(x for x, condition in [
            ("distance_extrapolation", s["distance_extrapolation"]),
            ("group_size_extrapolation", s["group_size_extrapolation"]),
            ("no_exact_distance_sample", len(gd) == 0),
            ("no_exact_distance_group_sample", len(gn) == 0),
        ] if condition) or "exact_distance_and_group_observed"
        rows.append(s)
    return pd.concat([grid.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def _records(d, mask, columns):
    return json.loads(d.loc[mask, ["row_id", "csv_line"] + columns].to_json(orient="records"))


def _paired(d, reps=20000):
    rng = np.random.default_rng(SEED)
    records = []
    pairdata = []
    # Descriptive strata retain the exact original paired recordings.
    strata = [("all", "all", d)]
    strata += [("Context", c, d.loc[d.Context.eq(c)]) for c in ["commuting", "searching", "after"]]
    strata += [("natural_CallType", c, d.loc[d.pair_calltype.eq(c)]) for c in ["flat", "mod", "tv"]]
    for stratum, level, sub in strata:
        for endpoint in ["response_main", "response_original", "h", "v_any", "v_original", "a_flag", "a_time"]:
            p = sub.pivot(index="expID", columns="Type", values=endpoint).astype(int)
            delta = (p["call"] - p["control"]).to_numpy()
            n = len(p)
            both = int((p["call"].eq(1) & p["control"].eq(1)).sum())
            only_call = int((p["call"].eq(1) & p["control"].eq(0)).sum())
            only_control = int((p["call"].eq(0) & p["control"].eq(1)).sum())
            neither = n - both - only_call - only_control
            boot = delta[rng.integers(0, n, (reps, n))].mean(axis=1)
            lo, hi = np.quantile(boot, [0.025, 0.975])
            rec = {"stratum": stratum, "level": level, "endpoint": endpoint, "n_pairs": n,
                   "both": both, "only_natural": only_call, "only_control": only_control,
                   "neither": neither, "natural_events": int(p["call"].sum()),
                   "control_events": int(p["control"].sum()), "natural_rate": p["call"].mean(),
                   "control_rate": p["control"].mean(), "paired_difference": delta.mean(),
                   "pair_bootstrap_ci_low": lo, "pair_bootstrap_ci_high": hi,
                   "mcnemar_exact_p": binomtest(only_call, only_call + only_control).pvalue
                       if only_call + only_control else 1.0}
            records.append(rec)
            if stratum == "all":
                for expid, v in p.iterrows():
                    pairdata.append({"expID": expid, "endpoint": endpoint,
                                     "natural": int(v["call"]), "control": int(v["control"]),
                                     "difference": int(v["call"] - v["control"])})
    return pd.DataFrame(records), pd.DataFrame(pairdata)


def run(root=None, out=None):
    source, out = paths(root, out)
    out.mkdir(parents=True, exist_ok=True)
    d = load_data(root)
    assert len(d) == 278 and d.expID.nunique() == 139
    pair_sizes = d.groupby("expID").agg(n=("Type", "size"), kinds=("Type", "nunique"))
    assert pair_sizes.eq(2).all().all()
    natural = d.loc[d.Type.eq("call")].set_index("expID")
    control = d.loc[d.Type.eq("control")].set_index("expID").loc[natural.index]
    assert natural.Context.eq(control.Context).all()
    assert natural.Date.eq(control.Date).all()
    assert d.VocalYesNo.eq(d.VocalNcalls.gt(d.VocalNcallsBefore)).all()
    assert d.ResponseYesNo.eq(d.response_original).all()
    assert d.v_any.eq(d.VocalLatency.notna()).all()
    assert d.h.eq(d.HeadsUpLatency.notna()).all()
    assert d.Npenguins.median() == 8
    assert d.loc[d.Type.eq("call"), "response_main"].sum() == 91
    assert d.loc[d.Type.eq("control"), "response_main"].sum() == 20
    for event, time in [("h", "HeadsUpLatency"), ("v_any", "VocalLatency"), ("a_flag", "ApproachLatency")]:
        assert d.loc[d[event].eq(1), time].between(0, 60).all()
    paired, pairdata = _paired(d)
    paired.to_csv(out / "paired_comparisons.csv", index=False, encoding="utf-8-sig")
    pairdata.to_csv(out / "paired_differences.csv", index=False, encoding="utf-8-sig")
    changes = pd.DataFrame({"expID": natural.index,
        "Distance_natural": natural.Distance.to_numpy(), "Distance_control": control.Distance.to_numpy(),
        "Npenguins_natural": natural.Npenguins.to_numpy(), "Npenguins_control": control.Npenguins.to_numpy()})
    changes["distance_changed"] = changes.Distance_natural.ne(changes.Distance_control)
    changes["group_size_changed"] = changes.Npenguins_natural.ne(changes.Npenguins_control)
    assert changes.distance_changed.sum() == 90
    assert changes.group_size_changed.sum() == 2
    changes.to_csv(out / "paired_covariate_changes.csv", index=False)
    d.to_csv(out / "derived_events.csv", index=False, encoding="utf-8-sig")
    counts = []
    for definition in ["main", "original", "time"]:
        for groupby in [["Type"], ["CallType"], ["Context", "CallType"]]:
            for keys, g in d.groupby(groupby):
                keys = keys if isinstance(keys, tuple) else (keys,)
                group = dict(zip(groupby, keys))
                for s in range(8):
                    counts.append({"definition": definition, "grouping": "+".join(groupby), **group,
                        "state": s, "bits": f"{s:03b}", "state_label": STATE_LABELS[s], "total": len(g),
                        "count": int(g[f"state_{definition}"].eq(s).sum()),
                        "proportion": float(g[f"state_{definition}"].eq(s).mean())})
    pd.DataFrame(counts).to_csv(out / "audit_eight_state_counts.csv", index=False, encoding="utf-8-sig")
    support = d.groupby(["Context", "CallType"]).agg(n=("expID", "size"),
        distance_min=("Distance", "min"), distance_max=("Distance", "max"),
        group_min=("Npenguins", "min"), group_max=("Npenguins", "max"),
        tracks=("PlaybackTrack", "nunique"), response_main=("response_main", "sum"),
        heads=("h", "sum"), vocal=("v_any", "sum"), approach=("a_flag", "sum")).reset_index()
    support.to_csv(out / "support_ranges.csv", index=False)
    grid = pd.DataFrame([{"Context": c, "CallType": k, "Distance": x, "Npenguins": 8,
                          "VocalNcallsBefore": 0}
        for c in ["commuting", "searching", "after"] for k in ["control", "flat", "mod", "tv"]
        for x in [50, 100, 150]])
    support_for_conditions(d, grid).to_csv(out / "support_representative.csv", index=False)
    tracks = d.groupby(["CallType", "PlaybackTrack"]).agg(n=("expID", "size"),
        experiments=("expID", "nunique"), days=("Date", "nunique"), response=("response_main", "sum")).reset_index()
    tracks.to_csv(out / "audit_tracks.csv", index=False)
    core = ["expID", "Type", "CallType", "HeadsUpYesNo", "HeadsUpLatency", "HeadsUpDuration",
            "ApproachYesNo", "ApproachLatency", "ApproachDuration", "VocalYesNo", "VocalLatency",
            "VocalNcallsBefore", "VocalNcalls"]
    audit = {
        "source": source.name, "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "n_rows": len(d), "n_pairs": d.expID.nunique(), "n_days": d.Date.nunique(),
        "group_size_median": float(d.Npenguins.median()), "seed": SEED,
        "pair_bootstrap_replicates": 20000,
        "pair_ci_scope": "Resamples complete expID pairs; conditional on observed playback tracks and sampling days. Does not cover novel sea-wave tracks or repeated natural-track/day clustering.",
        "pair_test_scope": "Exact two-sided McNemar/binomial on discordant pairs; descriptive unadjusted comparison; repeated tracks may affect generalization. Subgroup p-values are exploratory, unadjusted for multiplicity.",
        "paired_distance_changes": int(changes.distance_changed.sum()),
        "paired_group_size_changes": int(changes.group_size_changed.sum()),
        "pair_context_date_consistent": True,
        "events": {name: int(d[name].sum()) for name in ["h", "v_any", "v_original", "a_flag", "a_time", "response_main", "response_original", "response_time"]},
        "main_rates": d.groupby("Type").response_main.agg(["sum", "size", "mean"]).to_dict(orient="index"),
        "original_rates": d.groupby("Type").response_original.agg(["sum", "size", "mean"]).to_dict(orient="index"),
        "original_vocal_equals_post_gt_pre": True,
        "original_response_equals_original_three_behavior_union": True,
        "vocal_any_matches_latency_presence": True,
        "relative_calls_equals_clipped_difference": bool(d.VocalRelNCalls.eq((d.VocalNcalls-d.VocalNcallsBefore).clip(lower=0)).all()),
        "zero_heads_rows": _records(d, d.zero_heads_latency, core),
        "vocal_definition_conflict_rows": _records(d, d.conflict_vocal_definition, core),
        "approach_flag_time_conflict_rows": _records(d, d.conflict_approach_flag_time, core),
        "duration_audit": {},
        "track_counts": d.groupby("CallType").PlaybackTrack.nunique().to_dict(),
        "natural_track_reuse": "28 natural tracks (flat 11, mod 7, tv 10); 1 sea-wave control track used 139 times. Pair-track clusters include both recordings of each expID.",
        "source_track_discrepancy": "Original paper prose says 9 flat tracks; Data02 and Code1 contain 11 distinct flat labels. No unverifiable merging is made.",
        "missing_predictors": d[["Context", "CallType", "Distance", "Npenguins", "VocalNcallsBefore"]].isna().sum().to_dict(),
        "interpretation": "Group-level first event and union of behaviors, not an individual response probability; no observed action does not establish failure to perceive sound.",
    }
    for name in ["HeadsUp", "Approach"]:
        dur, lat = d[f"{name}Duration"], d[f"{name}Latency"]
        audit["duration_audit"][name] = {"max": float(dur.max()), "n_at_60": int(dur.eq(60).sum()),
            "n_latency_plus_duration_above_60": int((lat + dur > 60).sum()),
            "rows_latency_plus_duration_above_60": _records(d, lat+dur > 60, core),
            "policy": "60-coded duration cannot be interpreted as exact uncensored within-window duration when latency+duration>60. Preserve source; report cap and sensitivity min(duration,60-latency)."}
    (out / "audit_summary.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    dictionary = """# 第3问事件字典与审计约定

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
"""
    (out / "event_dictionary.md").write_text(dictionary, encoding="utf-8")
    return d


if __name__ == "__main__":
    frame = run()
    print(f"Audited {len(frame)} records / {frame.expID.nunique()} pairs.")
