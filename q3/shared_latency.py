"""Compare two conditional latency curves with identical occurrence probabilities."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .audit import paths
from .supplement_common import LAMBDAS, OUT, SEED, data, splits
from .supplement_time import (
    EPS, POINTS, TGRID, clock_cdf, fit_clock, occurrence_probabilities,
    prepare_occurrence,
)
from .time_intensity import endpoint, representative, support_rows


CONDITIONS = ["Context", "CallType", "Distance", "Npenguins", "VocalNcallsBefore"]
CONDITIONAL_POINTS = POINTS[POINTS < 60]
BOOTSTRAP_DRAWS = 5000


def empirical_cdf(events, times):
    """Estimate a shared CDF among observed responders on the reporting grid."""
    event_times = np.sort(times[events.astype(bool)])
    if not len(event_times):
        raise ValueError("Cannot estimate a conditional CDF without responders.")
    return np.searchsorted(event_times, TGRID, side="right") / len(event_times)


def tune_clock(d, events, times, occurrence_bank, endpoint_index):
    """Reuse the original truncated clock's four-time inner Brier criterion."""
    zero = EPS[endpoint_index] in ("heads", "any")
    observed = (times[:, None] <= POINTS) & events[:, None].astype(bool)
    candidates = []
    for penalty in LAMBDAS:
        errors = np.empty((len(d), len(POINTS)))
        for train, test, occurrence, _ in occurrence_bank:
            fit = fit_clock(d.iloc[train], events[train], times[train], penalty, zero)
            conditional = clock_cdf(fit, d.iloc[test])[:, POINTS]
            predicted = occurrence[:, endpoint_index, None] * conditional
            errors[test] = (predicted - observed[test]) ** 2
        candidates.append((float(errors.mean()), penalty))
    score, penalty = min(candidates)
    fit = fit_clock(d, events, times, penalty, zero)
    return fit, penalty, score


def checked_cdf(cdf, terminal):
    if (not np.isfinite(cdf).all()
            or (cdf < -1e-12).any()
            or (cdf > 1 + 1e-12).any()
            or (np.diff(cdf, axis=-1) < -1e-12).any()
            or not np.allclose(cdf[..., -1], terminal, rtol=0, atol=1e-12)):
        raise ValueError("Invalid or inconsistent latency CDF.")
    return float(np.max(np.abs(cdf[..., -1] - terminal)))


def fold_predictions(d):
    rows = []
    max_gap = 0.0
    terminal_error = 0.0
    for fold, (train, test) in enumerate(splits(d)):
        train_data = d.iloc[train].reset_index(drop=True)
        test_data = d.iloc[test]
        occurrence_bank, occurrence_model, occurrence_penalty, _ = prepare_occurrence(train_data)
        probability = occurrence_probabilities(occurrence_model.predict(test_data))
        for j, behavior in enumerate(EPS):
            train_events, train_times = endpoint(train_data, behavior)
            test_events, test_times = endpoint(test_data, behavior)
            clock, penalty, inner_score = tune_clock(
                train_data, train_events, train_times, occurrence_bank, j
            )
            shared = empirical_cdf(train_events, train_times)
            covariate = clock_cdf(clock, test_data)
            p60 = probability[:, j]
            shared_unconditional = p60[:, None] * shared
            covariate_unconditional = p60[:, None] * covariate
            checked_cdf(shared, 1.0)
            checked_cdf(covariate, 1.0)
            terminal_error = max(
                terminal_error, checked_cdf(shared_unconditional, p60),
                checked_cdf(covariate_unconditional, p60),
            )
            max_gap = max(max_gap, float(np.max(np.abs(
                shared_unconditional[:, -1] - covariate_unconditional[:, -1]
            ))))
            all_truth = ((test_times[:, None] <= POINTS)
                         & test_events[:, None].astype(bool))
            event_truth = test_times[:, None] <= CONDITIONAL_POINTS
            prediction = test_data[["expID", "csv_line"]].copy()
            prediction["fold"] = fold
            prediction["endpoint"] = behavior
            prediction["event"] = test_events
            prediction["observed_or_censor_time_s"] = test_times
            prediction["p60"] = p60
            prediction["joint_penalty"] = occurrence_penalty
            prediction["clock_penalty"] = penalty
            prediction["clock_inner_brier"] = inner_score
            prediction["training_responders"] = int(train_events.sum())
            prediction["training_zero_times"] = int(((train_times == 0) & (train_events == 1)).sum())
            for name, cond, uncond in (
                ("shared", np.broadcast_to(shared, covariate.shape), shared_unconditional),
                ("covariate", covariate, covariate_unconditional),
            ):
                prediction[f"{name}_brier_all"] = ((uncond[:, POINTS] - all_truth) ** 2).mean(axis=1)
                conditional_loss = ((cond[:, CONDITIONAL_POINTS] - event_truth) ** 2).mean(axis=1)
                prediction[f"{name}_brier_responders"] = np.where(test_events, conditional_loss, np.nan)
                prediction[f"{name}_G0"] = cond[:, 0]
                for time in CONDITIONAL_POINTS:
                    prediction[f"{name}_G{time}"] = cond[:, time]
                    prediction[f"{name}_F{time}"] = uncond[:, time]
            rows.append(prediction)
    predictions = pd.concat(rows, ignore_index=True).sort_values(["endpoint", "csv_line"])
    if (predictions.duplicated(["endpoint", "csv_line"]).any()
            or len(predictions) != len(EPS) * len(d)
            or predictions.groupby("expID")["fold"].nunique().ne(1).any()):
        raise ValueError("The held-out predictions must cover each experiment pair exactly once.")
    return predictions, max_gap, terminal_error


def summarize(predictions):
    pairs = pd.Index(sorted(predictions["expID"].unique()))
    rng = np.random.default_rng(SEED + 271)
    weights = rng.multinomial(len(pairs), np.repeat(1 / len(pairs), len(pairs)),
                             size=BOOTSTRAP_DRAWS)
    scores = []
    contrasts = []
    for scope, times in (("all", POINTS), ("responders", CONDITIONAL_POINTS)):
        primary_simulations = []
        for behavior in EPS:
            records = predictions[predictions["endpoint"].eq(behavior)]
            if scope == "responders":
                records = records[records["event"].eq(1)]
            losses = records[[f"shared_brier_{scope}", f"covariate_brier_{scope}"]]
            shared, covariate = losses.mean()
            by_pair = records.assign(delta=losses.iloc[:, 0] - losses.iloc[:, 1]).groupby("expID")
            group = by_pair["delta"].agg(["sum", "count"]).reindex(pairs, fill_value=0)
            denominator = weights @ group["count"].to_numpy()
            simulation = np.divide(
                weights @ group["sum"].to_numpy(), denominator,
                out=np.full(BOOTSTRAP_DRAWS, np.nan), where=denominator > 0,
            )
            low, high = np.nanquantile(simulation, [0.025, 0.975])
            scores.append(dict(endpoint=behavior, scope=scope, n_trials=len(records),
                               n_pairs=int(records["expID"].nunique()),
                               time_points_s=",".join(map(str, times)),
                               shared_brier=shared, covariate_brier=covariate))
            contrasts.append(dict(endpoint=behavior, scope=scope, shared_minus_covariate=shared - covariate,
                                  low_95=low, high_95=high,
                                  finite_draws=int(np.isfinite(simulation).sum())))
            if behavior != "any":
                primary_simulations.append(simulation)
        # Equal endpoint weights keep the rare approach response in the comparison.
        primary = [r for r in scores if r["scope"] == scope and r["endpoint"] != "any"]
        shared = float(np.mean([r["shared_brier"] for r in primary]))
        covariate = float(np.mean([r["covariate_brier"] for r in primary]))
        complete = np.mean(primary_simulations, axis=0)
        low, high = np.nanquantile(complete, [0.025, 0.975])
        scores.append(dict(endpoint="three_primary_average", scope=scope, n_trials=None,
                           n_pairs=None, time_points_s=",".join(map(str, times)),
                           shared_brier=shared, covariate_brier=covariate))
        contrasts.append(dict(endpoint="three_primary_average", scope=scope, shared_minus_covariate=shared - covariate,
                              low_95=low, high_95=high, finite_draws=int(np.isfinite(complete).sum())))
    return pd.DataFrame(scores), pd.DataFrame(contrasts)


def representative_predictions(d, joint_path):
    grid = representative()
    joint = pd.read_csv(joint_path)
    if joint.duplicated(CONDITIONS).any():
        raise ValueError("Joint probability table has duplicate representative conditions.")
    joint = grid.merge(joint, on=CONDITIONS, how="left", validate="one_to_one")
    eight = joint[[f"p_{i:03b}" for i in range(8)]].to_numpy()
    if (not np.isfinite(eight).all() or (eight < 0).any()
            or not np.allclose(eight.sum(axis=1), 1, rtol=0, atol=1e-12)):
        raise ValueError("Expected complete normalized eight-state probabilities.")
    probability = occurrence_probabilities(eight)
    recorded = joint[[f"p_{ep}" for ep in EPS]].to_numpy()
    if not np.allclose(probability, recorded, rtol=0, atol=1e-12):
        raise ValueError("Stored occurrence probabilities do not match the joint table.")
    occurrence_bank, _, _, _ = prepare_occurrence(d)
    summaries = []
    curves = []
    for j, behavior in enumerate(EPS):
        events, times = endpoint(d, behavior)
        clock, penalty, _ = tune_clock(d, events, times, occurrence_bank, j)
        shared = np.broadcast_to(empirical_cdf(events, times), (len(grid), len(TGRID)))
        covariate = clock_cdf(clock, grid)
        p60 = probability[:, j]
        support = support_rows(d, grid, events, times)
        summary = pd.concat([grid, support], axis=1).assign(
            endpoint=behavior, p60=p60, clock_penalty=penalty,
            conditional_training_responders=int(events.sum()),
        )
        curve = grid.loc[grid.index.repeat(len(TGRID))].reset_index(drop=True)
        curve["endpoint"] = behavior
        curve["time_s"] = np.tile(TGRID, len(grid))
        curve["p60"] = np.repeat(p60, len(TGRID))
        for name, conditional in (("shared", shared), ("covariate", covariate)):
            uncond = p60[:, None] * conditional
            checked_cdf(conditional, 1.0)
            checked_cdf(uncond, p60)
            summary[f"{name}_conditional_median_s"] = (conditional >= 0.5).argmax(axis=1)
            summary[f"{name}_unconditional_median_s"] = np.where(
                p60 >= 0.5, (uncond >= 0.5).argmax(axis=1), np.nan
            )
            summary[f"{name}_rmst60_s"] = (1 - uncond[:, :-1]).sum(axis=1)
            curve[f"{name}_conditional_cdf"] = conditional.ravel()
            curve[f"{name}_cdf"] = uncond.ravel()
        summaries.append(summary)
        curves.append(curve)
    return pd.concat(summaries, ignore_index=True), pd.concat(curves, ignore_index=True)


def run(out=None, joint_path=None):
    out = Path(out) if out is not None else OUT.parent / "shared_latency"
    joint_path = Path(joint_path) if joint_path is not None else out.parent / "joint_representative.csv"
    source, _ = paths()
    input_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    audit_path = joint_path.parent / "audit_summary.json"
    audit_status = "unavailable"
    if audit_path.is_file():
        previous_hash = json.loads(audit_path.read_text(encoding="utf-8"))["source_sha256"]
        if input_hash != previous_hash:
            raise ValueError("Q3 input SHA256 differs from the audit beside the joint table.")
        audit_status = "matched"
    d = data()
    predictions, max_gap, terminal_error = fold_predictions(d)
    scores, contrasts = summarize(predictions)
    summaries, curves = representative_predictions(d, joint_path)
    max_cdf60_representative_gap = float(
        (curves.loc[curves["time_s"].eq(60), ["shared_cdf", "covariate_cdf"]]
         .sub(curves.loc[curves["time_s"].eq(60), "p60"], axis="index")).abs().max().max()
    )
    summary = {
        "rows": len(d),
        "pairs": int(d["expID"].nunique()),
        "outer_folds": int(predictions["fold"].nunique()),
        "ordinary_event_counts": {ep: int(endpoint(d, ep)[0].sum()) for ep in EPS},
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "bootstrap_scope": "Complete expID pairs with fixed out-of-fold predictions. The same pair draws are used across endpoints.",
        "conditional_definition": "Observed responders only. Shared uses training-fold empirical CDF. Both CDFs retain zero-second mass.",
        "primary_endpoints": EPS[:3],
        "secondary_endpoint": "any is a separate marginal clock. It is not constrained to the union bounds at intermediate times.",
        "max_oof_p60_gap_between_models": max_gap,
        "max_oof_p60_gap_from_shared_occurrence": terminal_error,
        "max_representative_p60_gap_from_joint": max_cdf60_representative_gap,
        "representative_rows": len(summaries),
        "median_reporting_grid_step_s": 1,
        "representative_clock_scope": "Conditional median is the first grid second with G >= 0.5. Unconditional median is unavailable when P60 < 0.5. RMST60 is on the one-second grid.",
        "input_sha256": input_hash,
        "joint_table_input_audit": audit_status,
        "joint_table_sha256": hashlib.sha256(joint_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        "joint_table_hash_format": "SHA256 of stored CSV bytes with CRLF normalized to LF.",
    }
    out.mkdir(parents=True, exist_ok=True)
    for name, frame in (("oof_predictions", predictions), ("scores", scores),
                        ("paired_score_differences", contrasts), ("representative", summaries),
                        ("representative_curves", curves)):
        frame.to_csv(out / f"{name}.csv", index=False, lineterminator="\n", float_format="%.12g")
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(scores.to_string(index=False), flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--joint", type=Path, help="Representative joint probability CSV.")
    options = parser.parse_args()
    run(options.out, options.joint)
