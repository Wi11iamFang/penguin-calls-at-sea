"""Export one acoustic joint model's Q4 marginals and shared first-response predictions."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from .joint import STATES, add_probs, folds, grid, support
from .shared_latency import CONDITIONS, TGRID, checked_cdf, empirical_cdf
from .time_intensity import endpoint, support_rows


ENDPOINTS = {
    "heads": STATES[:, 0],
    "vocal": STATES[:, 1],
    "approach": STATES[:, 2],
    "any": np.arange(8) > 0,
}
SCHEMES = {"pair": "expID", "track": "pair_track"}
PROBABILITIES = [f"p_{i:03b}" for i in range(8)]
EVENT_COUNTS = {"heads": 68, "vocal": 85, "approach": 23, "any": 111}
EVENT_ID = ["csv_line", "expID", "pair_track", "CallType", "Context"]
OOF_SOURCE_FIELDS = EVENT_ID + ["Distance", "Npenguins", "VocalNcallsBefore"]
JOINT_RUN_ID = "q3-acoustic-joint-v1"
TIME_POINTS = (0, 3, 10, 30, 60)
DISTANCES = (50, 100, 150)
TOLERANCE = 2e-12


def csv_export(frame, path):
    frame.to_csv(path, index=False, lineterminator="\n", float_format="%.17g")


def probabilities(frame):
    p = frame[PROBABILITIES].to_numpy()
    if (not np.isfinite(p).all() or (p < 0).any()
            or not np.allclose(p.sum(axis=1), 1, atol=TOLERANCE, rtol=0)):
        raise ValueError("Invalid eight-state distribution")
    for name, mask in ENDPOINTS.items():
        if not np.allclose(frame[f"p_{name}"], p @ mask, atol=TOLERANCE, rtol=0):
            raise ValueError(f"Inconsistent joint marginal: {name}")
    return p


def observed_endpoints(d):
    results = {name: endpoint(d, name) for name in ENDPOINTS}
    if {name: int(e.sum()) for name, (e, _) in results.items()} != EVENT_COUNTS:
        raise ValueError("Unexpected event count for the official Data02 endpoints")
    state = d.state_main.to_numpy(int)
    for name, (e, _) in results.items():
        if not np.array_equal(e, ENDPOINTS[name][state]):
            raise ValueError(f"Occurrence and time flags disagree: {name}")
    return results


def occurrence_table(d, model):
    conditions = grid(range(5, 201, 5))
    occurrence = add_probs(conditions, model.predict(conditions))
    occurrence = pd.concat([occurrence, support(d, conditions, d.state_main)], axis=1)
    return occurrence.assign(
        vocal_definition="post_calls_gt_0", approach_definition="flag", model="acoustic",
        model_version=JOINT_RUN_ID, source="model_adjusted_prediction",
        baseline_condition="VocalNcallsBefore=0",
    )


def timing_summary(identifiers, name, p60, conditional, n, zero):
    cdf = p60[:, None] * conditional
    checked_cdf(conditional, 1.0)
    checked_cdf(cdf, p60)
    report = identifiers.copy()
    report["endpoint"] = name
    report["endpoint_role"] = "exploratory" if name == "any" else "primary"
    report["p60"] = p60
    report["conditional_training_responders"] = n
    report["conditional_training_zero_times"] = zero
    report["shared_conditional_median_s"] = TGRID[np.flatnonzero(conditional >= .5)[0]]
    report["shared_unconditional_median_s"] = np.where(p60 >= .5, (cdf >= .5).argmax(axis=1), np.nan)
    report["shared_rmst60_s"] = (1 - cdf[:, :-1]).sum(axis=1)
    for t in TIME_POINTS:
        report[f"shared_G{t}"] = conditional[t]
        report[f"shared_F{t}"] = cdf[:, t]
    return report, cdf


def scenario_timing(d, table, events):
    all_summaries, all_curves = [], []
    represented = table.Distance.isin(DISTANCES).to_numpy()
    for name, (flags, times) in events.items():
        g = empirical_cdf(flags, times)
        n = int(flags.sum())
        zero = int(((flags == 1) & (times == 0)).sum())
        p60 = table[f"p_{name}"].to_numpy()
        keys = table[CONDITIONS]
        checks = support_rows(d, keys, flags, times)
        summary, cdf = timing_summary(pd.concat([keys, checks], axis=1), name, p60, g, n, zero)
        all_summaries.append(summary)
        curves = summary.loc[represented, CONDITIONS + ["endpoint", "endpoint_role", "p60"]]
        curves = curves.loc[curves.index.repeat(len(TGRID))].reset_index(drop=True)
        curves["time_s"] = np.tile(TGRID, represented.sum())
        curves["shared_conditional_cdf"] = np.tile(g, represented.sum())
        curves["shared_cdf"] = cdf[represented].ravel()
        all_curves.append(curves)
    return pd.concat(all_summaries, ignore_index=True), pd.concat(all_curves, ignore_index=True)


def oof_blocks(d, oof):
    selected = oof.loc[oof.model.eq("acoustic")]
    if set(selected.validation) != set(SCHEMES):
        raise ValueError("Missing acoustic pair or track evaluation")
    if (len(selected) != 2 * len(d)
            or selected.duplicated(["validation", "csv_line"]).any()
            or not selected.fold.isin(range(5)).all()):
        raise ValueError("Missing, duplicate or invalid acoustic held-out fold assignments")
    probabilities(selected)
    for scheme, group in SCHEMES.items():
        for fold, (train, test) in enumerate(folds(d, group)):
            raw = d.iloc[test]
            held = selected.loc[selected.validation.eq(scheme) & selected.fold.eq(fold)]
            if set(held.csv_line) != set(raw.csv_line):
                raise ValueError(f"Acoustic OOF assignments differ from the Q3 {scheme} fold {fold}")
            held = held.set_index("csv_line", verify_integrity=True).loc[raw.csv_line].reset_index()
            if not all(np.array_equal(held[f], raw[f]) for f in OOF_SOURCE_FIELDS):
                raise ValueError(f"Acoustic OOF row identity differs in {scheme} fold {fold}")
            if not np.array_equal(held.state, raw.state_main):
                raise ValueError("Acoustic OOF states differ from the approved event definitions")
            if set(d.iloc[train][group]) & set(raw[group]):
                raise ValueError("Overlapping training and held-out groups")
            yield scheme, fold, train, test, held


def held_out_timing(d, oof, events):
    rows, clock_rows = [], []
    for scheme, fold, train, test, held in oof_blocks(d, oof):
        for name, (flags, times) in events.items():
            e, t = flags[train], times[train]
            g = empirical_cdf(e, t)
            n, zero = int(e.sum()), int(((e == 1) & (t == 0)).sum())
            identifiers = held[OOF_SOURCE_FIELDS].assign(validation=scheme, fold=fold)
            identifiers["event"] = flags[test]
            identifiers["observed_or_censor_time_s"] = times[test]
            report, cdf = timing_summary(identifiers, name, held[f"p_{name}"].to_numpy(), g, n, zero)
            scored = [3, 10, 30, 60]
            truth = (flags[test, None] == 1) & (times[test, None] <= scored)
            report["shared_brier_all"] = np.mean((cdf[:, scored] - truth) ** 2, axis=1)
            conditional_truth = times[test, None] <= scored[:3]
            report["shared_brier_responders"] = np.where(
                flags[test] == 1, np.mean((g[scored[:3]] - conditional_truth)**2, axis=1), np.nan
            )
            rows.append(report)
            clock_rows.append(pd.DataFrame(dict(validation=scheme, fold=fold, endpoint=name,
                                                time_s=TGRID, shared_conditional_cdf=g,
                                                conditional_training_responders=n)))
    return pd.concat(rows, ignore_index=True), pd.concat(clock_rows, ignore_index=True)


def empirical_check(times):
    """Direct proportions for validating the stored clock without reusing its algorithm."""
    return np.mean(times[:, None] <= TGRID[None, :], axis=0)


def check_waiting_summaries(rows, p60, g):
    cdf = p60[:, None] * g
    rmst = (1 - cdf[:, :-1]).sum(axis=1)
    conditional_median = TGRID[np.flatnonzero(g >= .5)[0]]
    unconditional_median = np.where(p60 >= .5, (cdf >= .5).argmax(axis=1), np.nan)
    if (not np.allclose(rows.shared_rmst60_s, rmst, atol=TOLERANCE, rtol=0)
            or not rows.shared_conditional_median_s.eq(conditional_median).all()
            or not np.array_equal(rows.shared_unconditional_median_s, unconditional_median, equal_nan=True)):
        raise ValueError("Stored waiting-time summaries disagree with the shared probabilities.")


def validate_exports(d, model, out):
    out = Path(out)
    full = pd.read_csv(out / "q4_conditional_probabilities.csv")
    representative = pd.read_csv(out / "joint_representative.csv")
    exact_conditions = grid(range(5, 201, 5))
    expected_support = support(d, exact_conditions, d.state_main)
    pd.testing.assert_frame_equal(full[CONDITIONS], exact_conditions, check_dtype=False)
    pd.testing.assert_frame_equal(full[expected_support.columns], expected_support, check_dtype=False)
    p = probabilities(full)
    if not np.allclose(p, model.predict(exact_conditions), atol=TOLERANCE, rtol=0):
        raise ValueError("Serialized Q4 probabilities do not replay the adopted model")
    subset = full.loc[full.Distance.isin(DISTANCES)].reset_index(drop=True)
    pd.testing.assert_frame_equal(representative, subset)
    probabilities(representative)

    events = observed_endpoints(d)
    curves = pd.read_csv(out / "shared_time_representative_curves.csv")
    time_full = pd.read_csv(out / "shared_time_q4.csv")
    time_rep = pd.read_csv(out / "shared_time_representative.csv")
    oof = pd.read_csv(out / "joint_oof.csv")
    held_time = pd.read_csv(out / "shared_time_oof.csv")
    held_clocks = pd.read_csv(out / "shared_time_fold_clocks.csv")
    pd.testing.assert_frame_equal(time_rep, time_full.loc[time_full.Distance.isin(DISTANCES)].reset_index(drop=True))
    if (len(curves) != 36*len(events)*len(TGRID)
            or len(time_full) != 480*len(events)
            or len(held_time) != 2*len(d)*len(events)
            or len(held_clocks) != 2*5*len(events)*len(TGRID)):
        raise ValueError("Unexpected number of Q3 shared time output rows")
    if curves.duplicated(CONDITIONS + ["endpoint", "time_s"]).any():
        raise ValueError("Duplicate Q3 time grid keys")
    source = pd.read_csv(out / "shared_time_figure_source.csv")
    figure_keys = (
        curves.Context.eq("commuting") & curves.Distance.eq(100)
        & curves.Npenguins.eq(8) & curves.VocalNcallsBefore.eq(0)
        & curves.endpoint.ne("any")
    )
    pd.testing.assert_frame_equal(source[curves.columns],
                                  curves.loc[figure_keys].reset_index(drop=True))
    for name, (e, t) in events.items():
        time_for_name = time_full.loc[time_full.endpoint.eq(name)].reset_index(drop=True)
        pd.testing.assert_frame_equal(time_for_name[CONDITIONS], full[CONDITIONS])
        p60 = full[f"p_{name}"].to_numpy()
        g = empirical_check(t[e == 1])
        if not np.allclose(time_for_name.p60, p60, atol=TOLERANCE, rtol=0):
            raise ValueError(f"Q4 shared time probability differs from the joint probability: {name}")
        check_waiting_summaries(time_for_name, p60, g)
        r = curves.loc[curves.endpoint.eq(name)]
        aligned = r.merge(representative[CONDITIONS + [f"p_{name}"]], on=CONDITIONS,
                          how="left", validate="many_to_one")
        if (not np.array_equal(aligned.time_s, np.tile(TGRID, len(representative)))
                or not np.allclose(aligned.p60, aligned[f"p_{name}"], atol=TOLERANCE, rtol=0)
                or not np.allclose(aligned.shared_conditional_cdf, g[aligned.time_s], atol=TOLERANCE, rtol=0)
                or not np.allclose(aligned.shared_cdf, aligned.p60 * g[aligned.time_s], atol=TOLERANCE, rtol=0)):
            raise ValueError(f"Representative shared curves do not factor as F=p60 G: {name}")

    for scheme, fold, train, test, held in oof_blocks(d, oof):
        for name, (e, t) in events.items():
            key = held_time.validation.eq(scheme) & held_time.fold.eq(fold) & held_time.endpoint.eq(name)
            rows = held_time.loc[key].set_index("csv_line", verify_integrity=True).loc[held.csv_line]
            clock_key = held_clocks.validation.eq(scheme) & held_clocks.fold.eq(fold) & held_clocks.endpoint.eq(name)
            clock = held_clocks.loc[clock_key].sort_values("time_s")
            g = empirical_check(t[train][e[train] == 1])
            p60 = held[f"p_{name}"].to_numpy()
            if (not np.array_equal(clock.time_s, TGRID)
                    or not np.array_equal(rows.event, e[test])
                    or not np.allclose(rows.observed_or_censor_time_s, t[test], atol=TOLERANCE, rtol=0)
                    or not np.allclose(rows.p60, p60, atol=TOLERANCE, rtol=0)
                    or not rows.conditional_training_responders.eq(e[train].sum()).all()
                    or not np.allclose(clock.shared_conditional_cdf, g, atol=TOLERANCE, rtol=0)):
                raise ValueError(f"Invalid OOF latency inputs: {scheme}/{fold}/{name}")
            check_waiting_summaries(rows, p60, g)
            for t_point in TIME_POINTS:
                if not np.allclose(rows[f"shared_F{t_point}"], p60*g[t_point], atol=TOLERANCE, rtol=0):
                    raise ValueError(f"Invalid OOF F({t_point}): {scheme}/{fold}/{name}")
    return {
        "passed": True,
        "q4_rows": len(full),
        "representative_rows": len(representative),
        "q4_waiting_rows": len(time_full),
        "representative_time_points": len(curves),
        "oof_time_rows": len(held_time),
        "oof_time_folds_train_only": True,
        "terminal_probability_equals_marginal": True,
        "support_matches_observations": True,
        "figure_source_matches_representative_curves": True,
        "time_interval_scope": "Point predictions. No frozen historical interval reused.",
        "any_scope": "Exploratory marginal clock. Intermediate joint timing is not modeled.",
    }


def export(d, model, oof, out):
    """Save the adopted joint predictions and link them to their empirical clocks."""
    from .acoustic_figures import render_shared_time

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    d = d.reset_index(drop=True)
    events = observed_endpoints(d)
    full = occurrence_table(d, model)
    probabilities(full)
    representative = full.loc[full.Distance.isin(DISTANCES)].reset_index(drop=True)
    summary, curves = scenario_timing(d, full, events)
    held_time, held_clocks = held_out_timing(d, oof, events)
    for name, frame in (
        ("q4_conditional_probabilities", full), ("joint_representative", representative),
        ("shared_time_q4", summary), ("shared_time_representative", summary.loc[summary.Distance.isin(DISTANCES)]),
        ("shared_time_representative_curves", curves), ("shared_time_oof", held_time),
        ("shared_time_fold_clocks", held_clocks),
    ):
        csv_export(frame, out / f"{name}.csv")
    render_shared_time(out, d, curves)
    checks = validate_exports(d, model, out)
    (out / "output_validation.json").write_text(json.dumps(checks, indent=2) + "\n",
                                               encoding="utf-8", newline="\n")
    return checks
