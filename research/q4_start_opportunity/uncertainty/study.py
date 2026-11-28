"""Fixed two-source uncertainty for an external shore startup-opportunity scenario.

This experiment only reads registered raw shoreside tables and archived Data02
observations. It fits no occurrence model and modifies no Q4 result or code.
"""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
RAW = ROOT / "q4/data/noise_stony_point"
DRAW_COUNT = 5000
SEED = 20261201
TOL = 2e-12
COUNTS = (
    "vigilance_count", "preening_count", "laying_count", "standing_count",
    "shaking_count", "locomotion_count", "fight_count",
)
EXPECTED = (
    "9dd355a9d5270be156e88b18319fa6f798efc33d70b8900a0b28ea4b851c5d2f",
    "708d90aa1d56a59e39f2b8193cf43592dc627ac0985cafac513f10e07096c303",
    "39319feda43812ee821c7178c05dc24b3d1b1912a0a7f46eb56b63ff01e73bf1",
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_table(frame, filename):
    frame.to_csv(OUT / filename, index=False, float_format="%.16g", lineterminator="\n")


def cdf(times, points):
    points = np.asarray(points, dtype=float)
    return np.searchsorted(np.sort(times), points, side="right") / len(times)


def two_short_floor(times, windows, short, requirement):
    candidates = np.unique(np.r_[0., times, windows[short], 60.])
    for cutoff in candidates:
        supplemented = windows.copy()
        supplemented[short] = np.maximum(supplemented[short], cutoff)
        keep = float(cdf(times, supplemented).mean())
        if keep >= requirement - TOL:
            return dict(status="sufficient", required_common_floor_s=float(cutoff),
                        resulting_mixture_retention=keep,
                        added_total_seconds=float((supplemented-windows).sum()))
    supplemented = windows.copy()
    supplemented[short] = 60.
    return dict(status="insufficient_with_only_two_supplemented",
                required_common_floor_s=np.nan,
                resulting_mixture_retention=float(cdf(times, supplemented).mean()),
                added_total_seconds=float((supplemented-windows).sum()))


def summarize_draws(draws, target):
    rows = []
    for field in (
        "mixture_retention", "mixture_minus_frozen_requirement",
        "uniform_fixed_time_retention", "mixture_minus_uniform_fixed_time",
        "uniform_draw_pooled_retention", "mixture_minus_uniform_draw_pooled",
    ):
        value = draws[field].to_numpy()
        valid = value[np.isfinite(value)]
        low, high = np.quantile(valid, [.025,.975])
        rows.append(dict(quantity=field, mean=float(valid.mean()), lower_95=float(low),
                         upper_95=float(high), valid_draws=len(valid),
                         probability_positive=float(np.mean(valid>0)) if "minus" in field else np.nan))
    keep = draws.mixture_retention.dropna()
    rows.append(dict(quantity="meets_frozen_requirement", mean=float((keep>=target-TOL).mean()),
                     lower_95=np.nan, upper_95=np.nan, valid_draws=len(keep),
                     probability_positive=np.nan))
    return pd.DataFrame(rows)


def main():
    paths = [RAW / f"DataTable_analysis{i}.csv" for i in (1,2,3)]
    for path, expected in zip(paths, EXPECTED):
        if sha(path) != expected:
            raise ValueError(f"Shore input identity changed: {path.name}")
    table1, table2, scans = [pd.read_csv(path, sep=";", encoding="utf-8-sig") for path in paths]
    denominator = scans[list(COUNTS)].sum(axis=1, min_count=1)
    scans["share"] = scans.vigilance_count/denominator
    scans["scan_denominator"] = denominator
    wide = scans.pivot(index=["video","noise","individual"], columns="time", values="share")
    valid = wide.notna().all(axis=1)
    if not valid.equals(wide.notna().any(axis=1)) or (valid.sum(), len(wide)) != (67,100):
        raise ValueError("Unexpected shore missingness")
    videos = wide.groupby(["video","noise"]).mean().dropna().reset_index()
    if len(videos) != 18:
        raise ValueError("Expected 18 complete-budget videos.")
    videos["loss"] = (videos.Playback-videos.Pre_playback)/(1-videos.Pre_playback)
    videos["remaining_s"] = 60*(1-videos.loss)
    pooled_loss = (videos.Playback.mean()-videos.Pre_playback.mean())/(1-videos.Pre_playback.mean())
    uniform_time = 60*(1-pooled_loss)
    windows = videos.remaining_s.to_numpy()
    short = np.argsort(windows)[:2]

    source_path = ROOT / "results/q3/derived_events.csv"
    events = pd.read_csv(source_path)
    natural = events.loc[events.CallType.ne("control")].copy()
    positive = natural.loc[natural.ApproachYesNo.eq(1)].copy()
    if (len(events), events.expID.nunique(), len(natural), len(positive)) != (278,139,139,23):
        raise ValueError("Incorrect sea trial or confirmed-approach endpoint.")
    if len(events.loc[events.CallType.eq("control") & events.ApproachYesNo.eq(1)]):
        raise ValueError("Unexpected positive control approach.")
    np.testing.assert_array_equal(events.a_flag, events.ApproachYesNo.eq(1))
    times = positive.ApproachLatency.to_numpy(float)
    if not np.isfinite(times).all():
        raise ValueError("Confirmed approach events must have exact times.")
    requirement = float(cdf(times, uniform_time))
    if not np.isclose(requirement,22/23,atol=1e-15,rtol=0):
        raise ValueError("Frozen old pooled retention changed.")
    full_mix = float(cdf(times, windows).mean())
    assert np.isclose(full_mix, .9082125603864734,atol=1e-14,rtol=0)
    tracks = sorted(natural.pair_track.unique())
    if len(tracks) != 28:
        raise ValueError("Expected all 28 natural tracks in the cluster population.")
    active_tracks = sorted(positive.pair_track.unique())

    shore_loo = []
    for i, row in videos.iterrows():
        retained = float(cdf(times, np.delete(windows,i)).mean())
        shore_loo.append(dict(left_out_video=row.video, left_out_noise=row.noise,
            removed_remaining_s=row.remaining_s, mixture_retention=retained,
            mixture_minus_fixed_uniform=retained-requirement,
            mixture_minus_frozen_requirement=retained-requirement,
            sign_flips_positive=bool(retained>requirement+TOL)))
    shore_loo = pd.DataFrame(shore_loo)

    sea_loo = []
    full_supplement = two_short_floor(times,windows,short,requirement)
    for track in active_tracks:
        take = positive.pair_track.ne(track)
        remaining = positive.loc[take,"ApproachLatency"].to_numpy(float)
        retained = float(cdf(remaining,windows).mean())
        comparison = float(cdf(remaining,uniform_time))
        sea_loo.append(dict(left_out_track=track, omitted_events=int((~take).sum()),
            remaining_events=len(remaining), mixture_retention=retained,
            uniform_fixed_time_retention=comparison,
            mixture_minus_uniform_fixed_time=retained-comparison,
            mixture_minus_frozen_requirement=retained-requirement,
            **two_short_floor(remaining,windows,short,requirement)))
    sea_loo = pd.DataFrame(sea_loo)

    # Draw all 28 natural tracks, including those with no observed approach.
    # Those tracks carry zero positive-event numerator and denominator.
    # A draw with no confirmed approach is explicitly left unestimable.
    track_index = {track:i for i,track in enumerate(tracks)}
    codes = positive.pair_track.map(track_index).to_numpy()
    event_n = np.bincount(codes,minlength=len(tracks))
    by_video = np.zeros((len(tracks),len(videos)))
    fixed_uniform = np.zeros(len(tracks))
    for i, track in enumerate(tracks):
        t = positive.loc[positive.pair_track.eq(track),"ApproachLatency"].to_numpy()
        by_video[i] = np.sum(t[:,None] <= windows[None,:],axis=0)
        fixed_uniform[i] = np.count_nonzero(t<=uniform_time)
    seed = np.random.SeedSequence(SEED)
    rng_shore, rng_sea = [np.random.default_rng(child) for child in seed.spawn(2)]
    ws = rng_shore.multinomial(len(videos),np.full(len(videos),1/len(videos)),DRAW_COUNT)
    wt = rng_sea.multinomial(len(tracks),np.full(len(tracks),1/len(tracks)),DRAW_COUNT)
    n_events = wt @ event_n
    mixed_numerator = np.sum((wt @ by_video) * ws,axis=1)
    mixed = np.divide(mixed_numerator, len(videos)*n_events,
                      out=np.full(DRAW_COUNT,np.nan),where=n_events>0)
    fixed = np.divide(wt @ fixed_uniform,n_events,
                      out=np.full(DRAW_COUNT,np.nan),where=n_events>0)
    pre_draw = ws @ videos.Pre_playback.to_numpy()/len(videos)
    during_draw = ws @ videos.Playback.to_numpy()/len(videos)
    draw_loss = (during_draw-pre_draw)/(1-pre_draw)
    draw_uniform_time = 60*(1-draw_loss)
    draw_uniform_numerator = np.sum((times[None,:] <= draw_uniform_time[:,None])*wt[:,codes],axis=1)
    draw_uniform = np.divide(draw_uniform_numerator,n_events,
                             out=np.full(DRAW_COUNT,np.nan),where=n_events>0)
    draws = pd.DataFrame(dict(draw=np.arange(DRAW_COUNT), approach_event_weight=n_events,
        shore_pooled_loss=draw_loss, shore_pooled_time_s=draw_uniform_time,
        mixture_retention=mixed, uniform_fixed_time_retention=fixed,
        uniform_draw_pooled_retention=draw_uniform,
        frozen_requirement=requirement, mixture_minus_frozen_requirement=mixed-requirement,
        mixture_minus_uniform_fixed_time=mixed-fixed,
        mixture_minus_uniform_draw_pooled=mixed-draw_uniform,
        # If the frozen radius was exactly at kappa=.05, the net-excess gap is
        # .05*(retention/requirement - 1), with occurrence held fixed.
        excess_gap_at_old_boundary_pp=5*(mixed/requirement-1)))
    boot_summary=summarize_draws(draws,requirement)
    low_gap, high_gap=np.nanquantile(draws.excess_gap_at_old_boundary_pp,[.025,.975])

    # Raw denominators and missingness for the two complete-video low-time tails.
    tail_evidence=[]
    wide_reset=wide.reset_index()
    for index in short:
        video=videos.iloc[index].video
        block=scans.loc[scans.video.eq(video)].copy()
        listed=wide_reset.loc[wide_reset.video.eq(video)].copy()
        listed["budget_observed"]=listed[["Pre_playback","Playback","Post_playback"]].notna().all(axis=1)
        listed=listed.merge(table2[["video","individual","score"]],on=["video","individual"],validate="one_to_one")
        for row in listed.itertuples(index=False):
            raw=block.loc[block.individual.eq(row.individual)].set_index("time")
            entry=dict(video=video,noise=videos.iloc[index].noise,individual=row.individual,
                       budget_observed=row.budget_observed,score=row.score,
                       video_remaining_s=videos.iloc[index].remaining_s)
            for phase in ("Pre_playback","Playback","Post_playback"):
                entry[phase+"_vigilance_scans"]=raw.loc[phase,"vigilance_count"]
                entry[phase+"_all_scans"]=raw.loc[phase,"scan_denominator"]
            tail_evidence.append(entry)
    raw_tail=pd.DataFrame(tail_evidence)
    enrollment=raw_tail.groupby("video",as_index=False).agg(
        enrolled=("individual","size"),scored=("budget_observed","sum"),
        score4=("score",lambda x:int(x.eq(4).sum())),
        remaining_s=("video_remaining_s","first"))
    group_trace=table1.pivot(index="video",columns="time",values="Nind")
    group_trace.columns=["group_"+x for x in group_trace.columns]
    enrollment=enrollment.merge(group_trace,on="video",validate="one_to_one")
    all_track_counts=pd.DataFrame(dict(track=tracks,approach_events=event_n))
    summary={
        "version":"q4-start-opportunity-uncertainty-v1",
        "fixed_comparison":"Complete-video time mixture minus a fixed old pooled 27.0543 s opportunity",
        "fixed_old_required_retention":requirement,
        "fixed_uniform_time_s":float(uniform_time),
        "point_mixture_retention":full_mix,
        "point_gap_retention_pp":100*(full_mix-requirement),
        "point_excess_gap_at_old_boundary_pp":5*(full_mix/requirement-1),
        "gap_excess_95_pp":[float(low_gap),float(high_gap)],
        "shore_videos":len(videos),"sea_natural_tracks":len(tracks),
        "sea_tracks_with_approach":len(active_tracks),"approach_events":len(times),
        "draws":DRAW_COUNT,"seed":SEED,"zero_approach_draws":int(np.count_nonzero(n_events==0)),
        "bootstrap_scope":"Independent complete-shore-video and all-natural-track draws; weighted positive-event CDF. Occurrence and frozen old requirement are fixed.",
        "complete_budget_scope":"67 individuals in 18 videos; 33 unavailable individual budgets and one all-missing video remain outside the time mixture.",
        "two_short_videos":enrollment.to_dict("records"),
        "two_short_floor_rule":"Other 16 video budgets fixed; raise each of the two initially shortest windows to at least a common floor.",
        "two_short_floor_full_sea":full_supplement,
        "leave_one_shore_delta_range":[float(shore_loo.mixture_minus_fixed_uniform.min()),float(shore_loo.mixture_minus_fixed_uniform.max())],
        "leave_one_sea_vs_uniform_delta_range":[float(sea_loo.mixture_minus_uniform_fixed_time.min()),float(sea_loo.mixture_minus_uniform_fixed_time.max())],
        "leave_one_sea_vs_frozen_gap_range":[float(sea_loo.mixture_minus_frozen_requirement.min()),float(sea_loo.mixture_minus_frozen_requirement.max())],
        "source_sha256":{**{path.relative_to(ROOT).as_posix():sha(path) for path in paths},
                         source_path.relative_to(ROOT).as_posix():sha(source_path)},
    }
    write_table(videos,"complete_video_budgets.csv")
    write_table(shore_loo,"leave_one_shore_video.csv")
    write_table(sea_loo,"leave_one_approach_track.csv")
    write_table(all_track_counts,"track_event_counts.csv")
    write_table(draws,"two_source_bootstrap.csv")
    write_table(boot_summary,"bootstrap_summary.csv")
    write_table(raw_tail,"short_video_raw_denominators.csv")
    write_table(enrollment,"short_video_enrollment.csv")
    (OUT/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8",newline="\n")
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    print(boot_summary.to_string(index=False))
    print(sea_loo.sort_values("required_common_floor_s").to_string(index=False))


if __name__=="__main__":
    main()
