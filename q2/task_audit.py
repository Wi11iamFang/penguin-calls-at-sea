"""Audit Q2 decisions and pass sets from archived predictions, without refitting.

This module separates conditional acoustic thresholds, observed/interpolated
pass sets, and fitted trends. No output is a calibrated biological recognition
probability, a new external validation, or a sampling confidence interval.
"""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from .__main__ import THRESHOLDS
from .uncertainty import CALLS, DISTANCES, METRICS, _aggregate_knots

EPS = 1e-12
INPUTS = ("validation_predictions.csv", "raw_nodes.csv", "fitted_curves.csv",
          "threshold_ranges.csv", "selection.json")


def validate_archived_design(predictions, required_models=()):
    """Require the archived three-call by five-distance design before scoring.

    This is separate from threshold_audit so small synthetic examples remain
    useful. A deleted row/group must not silently redefine n_expected.
    """
    required = {"model_id", "rule", "metric", "call", "distance_m", "split",
                "observed", "prediction", "status"}
    if not required.issubset(predictions.columns):
        raise ValueError(f"Missing columns: {sorted(required-set(predictions.columns))}")
    frame = predictions[predictions.split.eq("interior")]
    if frame.empty or frame[list(required-{"observed", "prediction"})].isna().any().any():
        raise ValueError("Missing interior design or identifiers")
    if not set(required_models).issubset(set(frame.model_id)):
        raise ValueError("A selected role model is missing from archived predictions")
    truth = frame.observed.to_numpy(float)
    if not np.isfinite(truth).all() or (np.abs(truth)>1).any():
        raise ValueError("Observed acoustic correlations must be finite and within [-1,1]")
    expected_points = {(call, float(d)) for call in CALLS for d in DISTANCES[1:-1]}
    expected_groups = {("components", metric) for metric in METRICS} | {("mean", "mean"), ("all", "all")}
    for model, model_frame in frame.groupby("model_id", sort=True):
        groups = set(zip(model_frame.rule, model_frame.metric))
        if groups != expected_groups:
            raise ValueError(f"Incomplete rule/metric groups for {model}")
        for (rule, metric), g in model_frame.groupby(["rule", "metric"], sort=True):
            points = set(zip(g.call, g.distance_m.astype(float)))
            if len(g) != len(expected_points) or points != expected_points or g.duplicated(["call", "distance_m"]).any():
                raise ValueError(f"Incomplete or duplicate held-out design for {model}/{rule}/{metric}")


def threshold_audit(predictions, thresholds=THRESHOLDS):
    """Full-group scores and point errors; any invalid prediction gates scores.

    Constant baselines use all observed truth labels, not a selected model's
    successful subset. Missing one class makes balanced accuracy undefined.
    The observations here are acoustic cell means, not listener judgements.
    """
    required = {"model_id", "rule", "metric", "call", "distance_m", "split",
                "observed", "prediction", "status"}
    if not required.issubset(predictions.columns):
        raise ValueError(f"Missing columns: {sorted(required-set(predictions.columns))}")
    frame = predictions[predictions.split.eq("interior")].copy()
    scores, errors = [], []
    for keys, g in frame.groupby(["model_id", "rule", "metric"], sort=True):
        key = dict(zip(("model_id", "rule", "metric"), keys))
        observed = g.observed.to_numpy(float)
        predicted = g.prediction.to_numpy(float)
        truth_ok = np.isfinite(observed)
        if (np.abs(observed[truth_ok]) > 1).any():
            raise ValueError("Observed correlations outside [-1,1]")
        prediction_finite = np.isfinite(predicted)
        prediction_legal = prediction_finite & (np.abs(predicted)<=1)
        valid = truth_ok & prediction_legal & g.status.eq("ok").to_numpy()
        complete = bool(valid.all())
        for tau in thresholds:
            tau = float(tau)
            actual, guess = observed >= tau, predicted >= tau
            positive = int((truth_ok & actual).sum())
            negative = int((truth_ok & ~actual).sum())
            tp = int((valid & actual & guess).sum())
            fn = int((valid & actual & ~guess).sum())
            fp = int((valid & ~actual & guess).sum())
            tn = int((valid & ~actual & ~guess).sum())
            sensitivity = tp / positive if complete and positive else np.nan
            specificity = tn / negative if complete and negative else np.nan
            near = truth_ok & (np.abs(observed - tau) <= .05 + EPS)
            near_valid = near & valid
            scores.append(dict(**key, threshold=tau, n_expected=len(g),
                n_scored=int(valid.sum()), n_positive=positive, n_negative=negative,
                n_distance_blocks=int(g.distance_m.nunique()), tp=tp, fn=fn, fp=fp, tn=tn,
                n_missing_truth=int((~truth_ok).sum()),
                n_nonfinite_predictions=int((~np.isfinite(predicted)).sum()),
                n_outside_legal_predictions=int((prediction_finite & ~prediction_legal).sum()),
                n_failed=int(g.status.eq("failed").sum()),
                n_unsupported=int(g.status.eq("unsupported").sum()), complete=complete,
                accuracy=(tp + tn) / len(g) if complete else np.nan,
                sensitivity=sensitivity, specificity=specificity,
                false_pass_rate=fp / negative if complete and negative else np.nan,
                false_fail_rate=fn / positive if complete and positive else np.nan,
                balanced_accuracy=(sensitivity + specificity) / 2,
                always_pass_accuracy=positive / len(g) if truth_ok.all() else np.nan,
                always_fail_accuracy=negative / len(g) if truth_ok.all() else np.nan,
                n_near_005=int(near.sum()), n_near_scored=int(near_valid.sum()),
                near_mae=float(np.abs(predicted[near] - observed[near]).mean())
                    if complete and near.any() else np.nan,
                near_bias=float((predicted[near] - observed[near]).mean())
                    if complete and near.any() else np.nan,
                truth_definition="held_out_observed_acoustic_aggregate_ge_threshold",
                validation_scope="five_interior_distance_blocks_not_new_sources"))
            for position, row in enumerate(g.itertuples(index=False)):
                if valid[position] and actual[position] == guess[position]:
                    continue
                errors.append(dict(**key, threshold=tau, call=row.call,
                    distance_m=row.distance_m, observed=row.observed,
                    prediction=row.prediction, prediction_status=row.status,
                    observed_pass=bool(actual[position]) if truth_ok[position] else None,
                    predicted_pass=bool(guess[position]) if valid[position] else None,
                    error_type=("false_pass" if guess[position] else "false_fail")
                        if valid[position] else "invalid_or_unsupported_prediction",
                    near_005=bool(near[position])))
    return pd.DataFrame(scores), pd.DataFrame(errors)


def pass_set(x, y, threshold):
    """Closed pass intervals of a piecewise-linear scalar curve on given knots.

    All operations are in the supplied coordinate. Callers convert log-distance
    interval endpoints to metres. Equality passes; isolated passing knots and
    threshold plateaus are retained. No extrapolation is attempted.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    if (x.ndim != 1 or y.shape != x.shape or len(x) < 2 or
            not np.isfinite(x).all() or not np.isfinite(y).all() or
            not np.all(np.diff(x) > 0) or not np.isfinite(threshold)):
        raise ValueError("Expected finite, increasing knots and matched finite values")
    delta = y - threshold
    delta[np.abs(delta) <= EPS] = 0.
    intervals, plateaus = [], []
    for i in range(len(x) - 1):
        left, right = float(x[i]), float(x[i+1])
        a, b = delta[i], delta[i+1]
        if a == 0 and b == 0:
            plateaus.append([left, right])
        if a >= 0 and b >= 0:
            intervals.append([left, right])
        elif a >= 0 or b >= 0:
            root = float(left - a * (right-left) / (b-a))
            intervals.append([left, root] if a >= 0 else [root, right])

    def merge(items):
        result = []
        for a, b in items:
            if result and a <= result[-1][1] + EPS:
                result[-1][1] = max(result[-1][1], b)
            else:
                result.append([a, b])
        return result

    intervals, plateaus = merge(intervals), merge(plateaus)
    passes_near = bool(intervals and abs(intervals[0][0] - x[0]) <= EPS)
    passes_far = bool(intervals and abs(intervals[-1][1] - x[-1]) <= EPS)
    if not passes_near:
        near_status, endpoint = "below_near", np.nan
    elif intervals[0][1] >= x[-1] - EPS:
        near_status, endpoint = "right_censored", float(x[-1])
    else:
        near_status, endpoint = "crossing", intervals[0][1]
    return dict(intervals=intervals, plateau_intervals=plateaus,
        interval_count=len(intervals), reentry_count=len(intervals)-int(passes_near),
        passes_near=passes_near, passes_far=passes_far,
        near_status=near_status, near_endpoint=endpoint)


def _pass_record(x, y, tau, coordinate, node_distances, node_values, **metadata):
    result = pass_set(x, y, tau)
    metres = (lambda v: float(2. ** v)) if coordinate == "log2" else float
    intervals = [[metres(a), metres(b)] for a, b in result.pop("intervals")]
    plateaus = [[metres(a), metres(b)] for a, b in result.pop("plateau_intervals")]
    endpoint = result.pop("near_endpoint")
    passing = np.asarray(node_distances)[np.asarray(node_values) >= tau-EPS]
    return dict(**metadata, threshold=float(tau), coordinate=coordinate,
        support_min_m=metres(x[0]), support_max_m=metres(x[-1]), **result,
        near_endpoint_m=metres(endpoint) if np.isfinite(endpoint) else np.nan,
        pass_intervals_m=json.dumps(intervals, separators=(",", ":")),
        threshold_plateaus_m=json.dumps(plateaus, separators=(",", ":")),
        total_passing_width_m=sum(b-a for a, b in intervals),
        last_input_passing_node_m=float(passing[-1]) if len(passing) else np.nan)


def raw_pass_sets(raw_nodes, thresholds=THRESHOLDS):
    rows = []
    for call, group in raw_nodes.groupby("call", sort=True):
        parts = np.array([group[group.metric.eq(m)].set_index("distance_m")
                          .loc[DISTANCES, "observed_mean"].to_numpy(float) for m in METRICS])
        for coordinate in ("distance", "log2"):
            base_x = DISTANCES if coordinate == "distance" else np.log2(DISTANCES)
            for rule in ("mean", "all", *METRICS):
                if rule in METRICS:
                    nodes = parts[METRICS.index(rule)]
                    x, y = base_x, nodes
                else:
                    x, y = _aggregate_knots(parts, rule, coordinate)
                    # Distinct pairwise intersections can round to the same
                    # coordinate when three components cross together. Remove
                    # exact duplicate coordinates and re-evaluate the component
                    # interpolants, rather than arbitrarily keeping one y.
                    # Nearby but unequal knots are retained; only pass_set's
                    # documented threshold/interval EPS semantics apply to them.
                    x = np.unique(x)
                    interpolated = np.array([np.interp(x, base_x, component)
                                             for component in parts])
                    y = interpolated.mean(axis=0) if rule == "mean" else interpolated.min(axis=0)
                    nodes = parts.mean(axis=0) if rule == "mean" else parts.min(axis=0)
                for tau in thresholds:
                    rows.append(_pass_record(x, y, float(tau), coordinate,
                        DISTANCES, nodes, model_id="raw_component_interpolant", call=call,
                        rule=rule, evidence_kind="observed_distance_means",
                        interval_scope="exact_for_specified_component_piecewise_linear_interpolant",
                        node_kind="observed_distance_mean", new_source_validated=False))
    return pd.DataFrame(rows)


def fitted_pass_sets(curves, models, thresholds=THRESHOLDS):
    rows = []
    for (model, call), g in curves[curves.model_id.isin(models)].groupby(["model_id", "call"]):
        g = g.sort_values("distance_m")
        x = g.distance_m.to_numpy(float)
        parts = g[list(METRICS)].to_numpy(float).T
        for rule in ("mean", "all", *METRICS):
            y = parts[METRICS.index(rule)] if rule in METRICS else (
                parts.mean(axis=0) if rule == "mean" else parts.min(axis=0))
            for tau in thresholds:
                rows.append(_pass_record(x, y, float(tau), "distance", x, y,
                    model_id=model, call=call, rule=rule,
                    evidence_kind="archived_fitted_trend",
                    interval_scope="linear_approximation_on_archived_dense_prediction_grid",
                    node_kind="evaluated_model_grid_not_observed_distance",
                    new_source_validated=False))
    return pd.DataFrame(rows)


def near_reference_decomposition(raw_nodes):
    """Algebraic correlation dissimilarity decomposition, not causal attribution."""
    rows = []
    for (call, metric), group in raw_nodes.groupby(["call", "metric"]):
        base = group[group.distance_m.eq(4.)]
        if len(base) != 1 or not np.isfinite(base.observed_mean.iloc[0]):
            raise ValueError("Each component must contain one finite 4 m mean")
        r4 = float(base.observed_mean.iloc[0])
        for row in group.sort_values("distance_m").itertuples(index=False):
            value = float(row.observed_mean)
            if not np.isfinite(value):
                raise ValueError("Decomposition requires finite observed means")
            rows.append(dict(call=call, metric=metric, distance_m=row.distance_m,
                observed_mean=value, reference_distance_m=4., mean_at_4m=r4,
                initial_dissimilarity_at_4m=1-r4, change_from_4m=r4-value,
                total_dissimilarity=1-value,
                reconstruction_error=((1-r4)+(r4-value))-(1-value),
                higher_correlation_than_4m=bool(value>r4+EPS),
                interpretation="algebraic_dissimilarity_not_energy_information_or_causal_loss"))
    return pd.DataFrame(rows)


def model_rule_controls(ranges, models):
    base = ranges[ranges.model_id.isin(models) & ranges.scenario.eq("baseline") &
                  ranges.weight.eq("equal") & ranges.rule.isin(["mean", "all"])].copy()
    cols = ["model_id", "call", "threshold", "radius_m", "status", "support_min_m", "support_max_m"]
    mean = base[base.rule.eq("mean")][cols]
    all_ = base[base.rule.eq("all")][cols]
    same = mean.merge(all_, on=["model_id", "call", "threshold"], suffixes=("_mean", "_all"), validate="one_to_one")
    both = same.status_mean.eq("crossing") & same.status_all.eq("crossing")
    same["mean_minus_all_m_if_both_crossings"] = np.where(both, same.radius_m_mean-same.radius_m_all, np.nan)
    same["interpretation"] = "rule_change_with_model_fixed_not_between_recommended_roles"
    other_cols = ["call", "rule", "threshold", "radius_m", "status", "support_min_m", "support_max_m"]
    left = base[base.model_id.eq(models[0])][other_cols]
    right = base[base.model_id.eq(models[1])][other_cols]
    comparison = left.merge(right, on=["call", "rule", "threshold"], suffixes=("_a", "_b"), validate="one_to_one")
    both = comparison.status_a.eq("crossing") & comparison.status_b.eq("crossing")
    comparison["model_a"], comparison["model_b"] = models
    comparison["a_minus_b_m_if_both_crossings"] = np.where(both, comparison.radius_m_a-comparison.radius_m_b, np.nan)
    comparison["interpretation"] = "model_change_with_rule_fixed_not_identified_causal_effect"
    return same, comparison


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(source, out):
    source, out = Path(source).resolve(), Path(out).resolve()
    if source == out:
        raise ValueError("Audit output must not overwrite the source directory")
    paths = {name: source/name for name in INPUTS}
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    before = {name: _hash(path) for name, path in paths.items()}
    selection = json.loads(paths["selection.json"].read_text(encoding="utf-8"))
    models = list(dict.fromkeys([selection["mean_model"], selection["bottleneck_model"]]))
    if len(models) != 2:
        raise ValueError("This audit expects two distinct archived role models")
    predictions = pd.read_csv(paths["validation_predictions.csv"])
    validate_archived_design(predictions, models)
    raw = pd.read_csv(paths["raw_nodes.csv"])
    scores, errors = threshold_audit(predictions)
    same_model, same_rule = model_rule_controls(pd.read_csv(paths["threshold_ranges.csv"]), models)
    tables = {"threshold_scores": scores, "threshold_point_errors": errors,
        "observed_pass_sets": raw_pass_sets(raw),
        "fitted_trend_pass_sets": fitted_pass_sets(pd.read_csv(paths["fitted_curves.csv"]), models),
        "near_reference_decomposition": near_reference_decomposition(raw),
        "same_model_rule_controls": same_model, "same_rule_model_controls": same_rule}
    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out/(name+".csv"), index=False, float_format="%.12g", lineterminator="\n")
    if before != {name: _hash(path) for name, path in paths.items()}:
        raise RuntimeError("Archived input changed during the audit")
    manifest = dict(version="q2-task-audit-v1", source_directory=str(source),
        inputs_sha256=before, code_sha256=_hash(Path(__file__)),
        dependency_code_sha256={name: _hash(Path(__file__).with_name(name))
                                for name in ("uncertainty.py", "__main__.py", "models.py")},
        runtime_versions=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__),
        selected_role_models=selection, thresholds=THRESHOLDS.tolist(),
        output_rows={name: len(table) for name, table in tables.items()},
        output_sha256={name+".csv": _hash(out/(name+".csv")) for name in tables},
        source_unchanged=True, refitted_models=False, changed_winner=False,
        not_bio_calibrated=True, external_validation=False,
        score_scope="archived_five_interior_distance_blocks; descriptive_post_selection_audit",
        pass_set_scope="interpolant_or_dense_grid_approximation; not_unobserved_true_pass_set",
        decomposition_scope="algebraic_correlation_dissimilarity; not_causal_or_energy_attribution",
        uncertainty_scope="no_sampling_confidence_intervals_created",
        decision_thresholds="contest_operating_scenarios_not_listener_psychometric_calibration")
    (out/"manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    lines = ["# 第二问任务对齐诊断", "", "本轮读取既有预测，没有重新拟合、改赢家或改原始数据。", "",
        "## 当前两种用途的阈值表现", "",
        "| 模型 / 规则 | 阈值 | TP / FN / FP / TN | 正确数 | 恒通过 / 恒失败正确数 | 平衡准确率 |", "|---|---:|---|---|---|---:|"]
    for model, rule in ((selection["mean_model"], "mean"), (selection["bottleneck_model"], "all")):
        block = scores[(scores.model_id==model)&(scores.rule==rule)&scores.threshold.isin([.5,.6,.7])]
        for r in block.itertuples(index=False):
            ba = f"{r.balanced_accuracy:.3f}" if np.isfinite(r.balanced_accuracy) else "不可评估"
            correct = str(r.tp+r.tn) if r.complete else "不完整"
            lines.append(f"| {model}/{rule} | {r.threshold:.2f} | {r.tp}/{r.fn}/{r.fp}/{r.tn} | {correct}/{r.n_expected} | {r.n_positive}/{r.n_negative} | {ba} |")
    lines += ["", "TP/FN/FP/TN以声学汇总量是否超过操作阈值为真值。每项通常只有五个距离块；不代表企鹅辨认准确率。", "",
        "## 通过集合与起点差异", "",
        "`observed_pass_sets.csv`同时给原距离和log2距离插值的全部通过区段，mean/min由三条组件插值后聚合。近端不通过时仍保留后面的通过岛；插值区段不是已连续实测的范围。", "",
        "`fitted_trend_pass_sets.csv`只给当前两个用途模型，并明确标记为已有稠密预测网格的线性近似。它与原始节点插值是不同对象。", "",
        "`near_reference_decomposition.csv`将1−r(d)分成1−r(4)与r(4)−r(d)。负的后项保留反弹，不代表负的物理能量损失。", "",
        "## 规则与模型分开比较", "",
        "`same_model_rule_controls.csv`固定模型比较平均与全部过线；`same_rule_model_controls.csv`固定规则比较两个模型。只在两者均为窗内交点时计算端点差，不把近端失败或右删失假装成精确半径。", "",
        "完整输入哈希、表义与验证边界见manifest.json。"]
    (out/"任务对齐诊断摘要.md").write_text("\n".join(lines)+"\n", encoding="utf-8", newline="\n")
    return manifest


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=root/"results/q2/fusion")
    parser.add_argument("--out", type=Path, default=root/"results/q2/task_audit")
    args = parser.parse_args()
    result = run(args.source, args.out)
    print(json.dumps({"out": str(args.out.resolve()), "rows": result["output_rows"],
                      "source_unchanged": result["source_unchanged"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
