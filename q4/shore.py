"""Audit the complete shore experiment and retain its video-level time budgets."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).with_name("data") / "noise_stony_point"
BEHAVIORS = ("vigilance", "preening", "laying", "standing", "shaking", "locomotion", "fight")
PHASES = ("Pre_playback", "Playback", "Post_playback")
DRAWS = 5000
SEED = 20261130
HASHES = (
    "9dd355a9d5270be156e88b18319fa6f798efc33d70b8900a0b28ea4b851c5d2f",
    "708d90aa1d56a59e39f2b8193cf43592dc627ac0985cafac513f10e07096c303",
    "39319feda43812ee821c7178c05dc24b3d1b1912a0a7f46eb56b63ff01e73bf1",
)
SOURCE_DOI = "10.5281/zenodo.23923079"
ARTICLE_DOI = "10.1016/j.scitotenv.2026.182372"


def _loss(pre, during):
    denominator = 1 - np.mean(pre)
    if denominator <= 0:
        raise ValueError("The non-vigilance baseline is zero.")
    return float((np.mean(during) - np.mean(pre)) / denominator)


def _read(source_dir):
    files = [Path(source_dir) / f"DataTable_analysis{i}.csv" for i in (1, 2, 3)]
    hashes = {file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in files}
    if tuple(hashes.values()) != HASHES:
        raise ValueError("The shore data bytes differ from the registered public originals.")
    return [pd.read_csv(file, sep=";", encoding="utf-8-sig") for file in files], hashes


def _activity_shifts(video_phases, complete, weights):
    rows = []
    index = pd.MultiIndex.from_frame(complete[["video", "noise"]])
    for behavior in BEHAVIORS:
        phase = video_phases.pivot(index=["video", "noise"], columns="time",
                                   values=behavior + "_share").loc[index]
        for period in ("Playback", "Post_playback"):
            differences = (phase[period] - phase.Pre_playback).to_numpy()
            low, high = np.quantile(weights @ differences / len(complete), [.025, .975])
            rows.append({
                "behavior": behavior, "phase": period, "videos": len(complete),
                "baseline_share": float(phase.Pre_playback.mean()),
                "phase_share": float(phase[period].mean()),
                "difference_pp": float(100 * differences.mean()),
                "low_95_pp": float(100 * low), "high_95_pp": float(100 * high),
            })
    result = pd.DataFrame(rows)
    if not np.allclose(result.groupby("phase").difference_pp.sum(), 0, atol=1e-10, rtol=0):
        raise ArithmeticError("Activity shares must retain their compositional total.")
    return result


def _fixed_video_predictions(complete):
    rows = []
    for held in complete.itertuples():
        train = complete[complete.video.ne(held.video)]
        for method in ("pooled_loss", "noise_level_loss", "baseline_affine"):
            if method == "baseline_affine":
                design = np.column_stack([np.ones(len(train)), train.Pre_playback])
                coef = np.linalg.lstsq(design, train.Playback.to_numpy(), rcond=None)[0]
                prediction = coef @ [1, held.Pre_playback]
                n_used = len(train)
            else:
                block = train if method == "pooled_loss" else train[train.noise.eq(held.noise)]
                estimate = _loss(block.Pre_playback, block.Playback)
                prediction = held.Pre_playback + (1 - held.Pre_playback) * estimate
                n_used = len(block)
            rows.append(dict(video=held.video, noise=held.noise, method=method,
                             n_train_available=len(train), n_train_used=n_used,
                             baseline=held.Pre_playback, observed=held.Playback,
                             predicted=float(np.clip(prediction, 0, 1))))
    predictions = pd.DataFrame(rows)
    predictions["squared_error"] = (predictions.predicted - predictions.observed)**2
    scores = predictions.groupby("method", as_index=False).agg(
        videos=("video", "size"), mse=("squared_error", "mean"))
    scores["rmse"] = np.sqrt(scores.mse)
    return predictions, scores


def analyze(source_dir=DATA):
    """Return all 100 individual records, all 19 videos and the complete-budget analysis."""
    (groups, scores, scans), hashes = _read(source_dir)
    if (len(groups), len(scores), len(scans)) != (76, 100, 300):
        raise ValueError("Unexpected shore table dimensions.")
    if (groups.duplicated(["video", "time"]).any()
            or scores.duplicated(["video", "individual"]).any()
            or scans.duplicated(["video", "individual", "time"]).any()):
        raise ValueError("Duplicate observation identities in the shore inputs.")
    if set(scans.time) != set(PHASES) or set(groups.time) != {"t0", "t2", "t4", "t6"}:
        raise ValueError("Unexpected observation phase labels.")
    if set(groups.video) != set(scores.video) or set(scores.video) != set(scans.video):
        raise ValueError("The shore tables have different video identities.")

    counts = scans[[name + "_count" for name in BEHAVIORS]]
    complete_row = counts.notna().all(axis=1)
    if not complete_row.equals(counts.notna().any(axis=1)):
        raise ValueError("Partial behavior-count missingness needs an explicit analysis rule.")
    if (counts.lt(0).any().any() or
            not np.equal(counts[complete_row], np.floor(counts[complete_row])).all().all()):
        raise ValueError("Expected nonnegative integer scan counts.")
    scans = scans.copy()
    scans["n_scans"] = counts.sum(axis=1, min_count=1)
    for name in BEHAVIORS:
        scans[name + "_share"] = scans[name + "_count"] / scans.n_scans
    individual = scans.pivot(index=["video", "noise", "individual"], columns="time",
                             values="vigilance_share").reset_index()
    observed = individual[list(PHASES)].notna().all(axis=1)
    if not observed.equals(individual[list(PHASES)].notna().any(axis=1)):
        raise ValueError("Individuals must have either all three phases or all three missing.")
    individual["budget_observed"] = observed
    individual = individual.merge(scores[["video", "individual", "score", "noise"]].rename(
        columns={"noise": "score_table_noise"}), on=["video", "individual"], how="outer",
        validate="one_to_one", indicator=True)
    if not individual["_merge"].eq("both").all():
        raise ValueError("Reaction scores and time budgets have different individual identities.")
    individual = individual.drop(columns="_merge")
    individual["score4"] = individual.score.eq(4)
    individual["score_missing"] = individual.score.isna()
    if (int(individual.budget_observed.sum()), int((~individual.budget_observed).sum()),
            int(individual.score4.sum())) != (67, 33, 21):
        raise ValueError("Unexpected complete records or raw score-4 count.")

    video_phases = scans.groupby(["video", "noise", "time"], as_index=False)[
        [name + "_share" for name in BEHAVIORS]].mean()
    videos = video_phases.pivot(index=["video", "noise"], columns="time",
                                values="vigilance_share").reset_index()
    enrolled = individual.groupby(["video", "noise"], as_index=False).agg(
        n_enrolled=("individual", "size"), n_scored=("budget_observed", "sum"),
        score4_n=("score4", "sum"), n_score_missing=("score_missing", "sum"),
        reaction_score_mean=("score", "mean"))
    videos = videos.merge(enrolled, on=["video", "noise"], validate="one_to_one")
    movement = groups.pivot(index="video", columns="time", values="Nind")
    movement.columns = ["group_" + str(name) for name in movement.columns]
    videos = videos.merge(movement, on="video", validate="one_to_one")
    labels = groups[groups.time.eq("t0")][["video", "noise"]].rename(
        columns={"noise": "group_table_noise"})
    videos = videos.merge(labels, on="video", validate="one_to_one")
    videos["complete_budget"] = videos.Playback.notna()
    videos["scored_fraction"] = videos.n_scored / videos.n_enrolled
    videos["lost_fraction"] = (videos.Playback - videos.Pre_playback) / (1 - videos.Pre_playback)
    videos["remaining_seconds_full_transfer"] = 60 * (1 - videos.lost_fraction)
    videos["during_excess_pp"] = 100 * (videos.Playback - videos.Pre_playback)
    videos["recovery_excess_pp"] = 100 * (videos.Post_playback - videos.Pre_playback)
    videos["has_score4"] = videos.score4_n.gt(0)
    videos["minimum_later_group_count"] = videos[["group_t2", "group_t4", "group_t6"]].min(axis=1)
    videos["any_net_group_deficit"] = videos.minimum_later_group_count.lt(videos.group_t0)
    videos["largest_net_group_deficit"] = (videos.group_t0 - videos.minimum_later_group_count).clip(lower=0)
    videos["last_group_change"] = videos.group_t6 - videos.group_t0
    complete = videos[videos.complete_budget].copy()
    if len(complete) != 18 or not complete.lost_fraction.between(0, 1).all():
        raise ValueError("Expected 18 valid complete-video loss fractions.")
    videos["mixture_weight"] = np.where(videos.complete_budget, 1 / len(complete), 0)
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(len(complete), np.repeat(1 / len(complete), len(complete)), DRAWS)
    mean_pre = weights @ complete.Pre_playback.to_numpy() / len(complete)
    mean_during = weights @ complete.Playback.to_numpy() / len(complete)
    low, high = np.quantile((mean_during - mean_pre) / (1 - mean_pre), [.025, .975])
    pooled = _loss(complete.Pre_playback, complete.Playback)
    activity = _activity_shifts(video_phases, complete, weights)
    predictions, score = _fixed_video_predictions(complete)

    # Completion bounds explicitly allow each unavailable individual phase share
    # in [0,1], with equal video weights and equal individual weights within video.
    fraction = videos.scored_fraction
    pre_min = float((fraction * videos.Pre_playback.fillna(0)).mean())
    during_min = float((fraction * videos.Playback.fillna(0)).mean())
    missing_weight = float((1 - fraction).mean())
    missing_low = (during_min - pre_min - missing_weight) / (1 - pre_min - missing_weight)
    missing_high = (during_min + missing_weight - pre_min) / (1 - pre_min)

    missing_score = individual.groupby(["budget_observed", "score"], dropna=False).size().rename(
        "n").reset_index()
    missing_noise = individual.groupby("noise", as_index=False).agg(
        n_enrolled=("individual", "size"), n_scored=("budget_observed", "sum"))
    missing_noise["scored_fraction"] = missing_noise.n_scored / missing_noise.n_enrolled
    score_deficit = videos.groupby(["has_score4", "any_net_group_deficit"]).size().rename(
        "videos").reset_index()
    conflicts = videos.loc[videos.noise.ne(videos.group_table_noise),
                           ["video", "noise", "group_table_noise"]].copy()
    score_conflicts = individual.loc[individual.noise.ne(individual.score_table_noise),
                                    ["video", "noise", "score_table_noise"]].drop_duplicates()
    scan_totals = scans.groupby("time", as_index=False).agg(
        rows=("individual", "size"), observed_rows=("n_scans", "count"),
        min_scans=("n_scans", "min"), max_scans=("n_scans", "max"))
    summary = {
        "version": "q4-shore-evidence-v1", "source_doi": SOURCE_DOI, "article_doi": ARTICLE_DOI,
        "source_hashes": hashes, "license": "CC-BY-4.0",
        "individuals": 100, "videos": 19, "scored_individuals": 67,
        "unavailable_budgets": 33, "complete_videos": 18,
        "score4_individuals": 21,
        "score4_with_unavailable_budget": int(individual.loc[individual.score4, "budget_observed"].eq(False).sum()),
        "score4_definition": "Raw code retained; its behavioral meaning is pending the source codebook.",
        "mean_vigilance": {phase: float(complete[phase].mean()) for phase in PHASES},
        "pooled_lost_fraction": pooled, "complete_video_loss_mean": float(complete.lost_fraction.mean()),
        "pooled_loss_video_interval": [float(low), float(high)], "bootstrap_draws": DRAWS,
        "bootstrap_unit": "complete video, 18 clusters", "bootstrap_seed": SEED,
        "missing_completion_loss_bounds": [float(missing_low), float(missing_high)],
        "missing_complete_video_weight": missing_weight,
        "missing_completion_scope": "19 video means; unavailable individual phase shares independently span [0,1].",
        "group_total_by_label": {name: int(videos["group_" + name].sum()) for name in ("t0", "t2", "t4", "t6")},
        "no_scan_timestamps": True,
        "mixture_population": "18 complete-budget videos, each with equal weight; conditioning on observable individual budgets.",
        "shore_to_sea_scope": "An external time-allocation scenario; sea transfer eta is specified, not estimated.",
        "label_conflicts": conflicts.to_dict("records"),
        "score_table_label_conflicts": score_conflicts.to_dict("records"),
    }
    tables = {
        "individual_evidence": individual,
        "video_budgets": videos,
        "activity_shifts": activity,
        "missing_by_score": missing_score,
        "missing_by_noise": missing_noise,
        "score_and_net_deficit": score_deficit,
        "noise_label_conflicts": conflicts,
        "fixed_oof": predictions,
        "fixed_scores": score,
        "scan_totals": scan_totals,
    }
    return tables, summary


def export(out, source_dir=DATA):
    """Write the complete shore evidence and return (tables, summary)."""
    tables, summary = analyze(source_dir)
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(folder / f"{name}.csv", index=False, float_format="%.17g", lineterminator="\n")
    (folder / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8", newline="\n")
    return tables, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    _, report = export(options.out)
    print(json.dumps(report, ensure_ascii=False))
