"""Frozen acoustic structure as a replacement for free type-distance slopes.

This exploratory study leaves production Q2/Q3 untouched. The four candidates,
target and tolerance rule are fixed in STRUCTURE_DECISION_PROTOCOL.md.
"""
import argparse
import json
import platform
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from . import functional as f

ROOT = Path(__file__).resolve().parents[2]
METHODS = ("compact", "free", "acoustic", "quadratic")
COMPACT_INDICES = tuple(range(8)) + (11, 12)
COMPACT_FEATURES = tuple(f.BASE_FEATURES[i] for i in COMPACT_INDICES)
CS, SEED = f.CS, f.SEED
TOLERANCE = .002
COMPARISONS = (("acoustic", "free"), ("acoustic", "compact"),
               ("acoustic", "quadratic"), ("free", "compact"),
               ("free", "quadratic"), ("quadratic", "compact"))
DEFAULT_OUT = ROOT / "results/q2/structure_decision/structure"


def feature_names(method):
    if method == "free":
        return tuple(f.BASE_FEATURES)
    if method == "compact":
        return COMPACT_FEATURES
    if method in ("acoustic", "quadratic"):
        return (*COMPACT_FEATURES, "frozen_M7_equal_mean" if method == "acoustic"
                else "natural_log_distance_squared")
    raise ValueError(f"Unknown fixed method: {method}")


def design(frame, cues, method):
    """Deterministic row-local design: no estimated preprocessing or outcomes."""
    names = feature_names(method)
    a = f.base_design(frame)
    if method == "free":
        return a
    a = a[:, COMPACT_INDICES]
    if method == "compact":
        return a
    natural = frame.CallType.ne("control").to_numpy()
    if method == "acoustic":
        parts = np.asarray(cues, float)
        if parts.shape != (len(frame), 3) or not np.isfinite(parts).all():
            raise ValueError("Expected finite, aligned frozen component values")
        if np.any(parts[natural] <= 0) or np.any(parts[natural] > 1):
            raise ValueError("Natural frozen correlations must be in (0,1]")
        if not np.all(parts[~natural] == 0):
            raise ValueError("Control must have zero frozen component values")
        extra = parts.mean(axis=1)
    else:
        extra = np.where(natural, np.log(frame.Distance.to_numpy(float) / 50.)**2, 0.)
    result = np.column_stack([a, extra])
    if result.shape[1] != len(names) or not np.isfinite(result).all():
        raise ValueError("Invalid fixed design")
    return result


def fit_predict(train, test, y_train, cues_train, cues_test, method, C):
    """Train-only scaling; free uses the original numerical path unchanged."""
    names = feature_names(method)
    y = np.asarray(y_train, int)
    if y.shape != (len(train),) or set(y) != {0, 1}:
        raise ValueError("Training labels must contain both binary outcomes")
    if float(C) not in CS:
        raise ValueError("C is not in the frozen candidate set")
    if method == "free":
        prediction, details = f.fit_predict(train, test, y, None, None, C)
    else:
        a, b = design(train, cues_train, method), design(test, cues_test, method)
        scaler = StandardScaler().fit(a)
        model = LogisticRegression(C=float(C), solver="lbfgs", max_iter=3000,
                                   tol=1e-9, random_state=SEED)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model.fit(scaler.transform(a), y)
        prediction = model.predict_proba(scaler.transform(b))[:, 1]
        extra = method in ("acoustic", "quadratic")
        details = dict(
            scaler_mean=scaler.mean_.tolist(), scaler_scale=scaler.scale_.tolist(),
            model_coefficients=model.coef_[0].tolist(),
            intercept=float(model.intercept_[0]), iterations=int(model.n_iter_[0]),
            extra_coefficient_standardized=float(model.coef_[0, -1]) if extra else None,
            extra_coefficient_unscaled=float(model.coef_[0, -1] / scaler.scale_[-1])
            if extra else None, residualizer=None)
    if not np.isfinite(prediction).all():
        raise RuntimeError("Nonfinite fitted probability")
    details.update(feature_names=list(names), feature_count=len(names),
                   behavior_coefficient_count_including_intercept=len(names) + 1,
                   residualization="none")
    return prediction, details


def choose(table, method):
    # This reproduces functional.choose for a single fixed candidate, including
    # its 12-decimal Brier tie rule and smaller-C tie break.
    return f.choose(table, (method,))


def select_inner(frame, cues, group="expID"):
    group = {"pair": "expID", "track": "pair_track"}.get(group, group)
    y = frame.observed.to_numpy(int)
    splits = f.make_splits(frame, group, n_splits=4)
    membership, rows = [], []
    for inner, (train, test) in enumerate(splits, 1):
        for i in test:
            row = frame.iloc[i]
            membership.append(dict(inner_fold=inner,
                source_row_1based=int(row.source_row_1based), expID=int(row.expID),
                pair_track=row.pair_track, role="inner_validation"))
    for order, method in enumerate(METHODS):
        for C in CS:
            oof = np.full(len(frame), np.nan)
            for train, test in splits:
                prediction, _ = fit_predict(
                    frame.iloc[train], frame.iloc[test], y[train], cues[train], cues[test],
                    method, C)
                oof[test] = prediction
            if not np.isfinite(oof).all():
                raise RuntimeError("Incomplete inner predictions")
            rows.append(dict(candidate=method, candidate_order=order, C=float(C),
                inner_brier=float(np.mean((oof-y)**2)),
                inner_log_loss=f.binary_log_loss(y, oof), n_inner_scored=len(y),
                n_inner_groups=int(frame[group].nunique())))
    return pd.DataFrame(rows), pd.DataFrame(membership)


def summarize(oof):
    rows, calibration = [], []
    for subset, block in subsets(oof):
        y = block.observed.to_numpy(int)
        for method in METHODS:
            p = block["p_"+method].to_numpy(float)
            rows.append(dict(method=method, subset=subset, n=len(block),
                pairs=int(block.expID.nunique()), tracks=int(block.pair_track.nunique()),
                events=int(y.sum()), brier=float(np.mean((p-y)**2)),
                log_loss=f.binary_log_loss(y, p), mean_prediction=float(p.mean()),
                observed_rate=float(y.mean()), calibration_bias=float(p.mean()-y.mean())))
            buckets = np.minimum((p*5).astype(int), 4)
            for bucket in range(5):
                take = buckets == bucket
                calibration.append(dict(method=method, subset=subset, bin=bucket,
                    lower=bucket/5, upper=(bucket+1)/5, n=int(take.sum()),
                    observed_rate=float(y[take].mean()) if take.any() else np.nan,
                    mean_prediction=float(p[take].mean()) if take.any() else np.nan))
    return pd.DataFrame(rows), pd.DataFrame(calibration)


def subsets(oof):
    yield "all", oof
    yield "natural", oof[oof.Type.eq("call")]
    yield "control", oof[oof.Type.eq("control")]


def bootstrap_comparisons(oof, group="expID", draws=5000, seed=SEED):
    """Six planned contrasts; a shared cluster draw preserves paired comparisons."""
    if not isinstance(draws, (int, np.integer)) or draws < 1:
        raise ValueError("Positive integer bootstrap draws required")
    group = {"pair": "expID", "track": "pair_track"}.get(group, group)
    rng = np.random.default_rng(seed)
    rows = []
    for subset, block in subsets(oof):
        groups, codes = np.unique(block[group].astype(str), return_inverse=True)
        if not len(groups):
            raise ValueError("Empty scoring subset")
        weights = rng.multinomial(len(groups), np.full(len(groups), 1/len(groups)), size=draws)
        count = np.bincount(codes)
        denominator = weights @ count
        y = block.observed.to_numpy(float)
        losses = {}
        for method in METHODS:
            p = block["p_"+method].to_numpy(float)
            if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
                raise ValueError("Invalid OOF probability")
            clipped = np.clip(p, 1e-15, 1-1e-15)
            losses[method] = dict(brier=(p-y)**2,
                log_loss=-y*np.log(clipped)-(1-y)*np.log1p(-clipped))
        for method, reference in COMPARISONS:
            for metric in ("brier", "log_loss"):
                difference = losses[method][metric]-losses[reference][metric]
                sums = np.bincount(codes, weights=difference, minlength=len(groups))
                sampled = weights @ sums / denominator
                lower, upper = np.quantile(sampled, [.025, .975])
                rows.append(dict(method=method, reference=reference, subset=subset,
                    metric=metric, difference=float(difference.mean()), lower=float(lower),
                    upper=float(upper), n=len(block), groups=len(groups), group=group,
                    draws=int(draws), seed=int(seed),
                    interval_scope="paired_fixed_oof_cluster_composition_not_retrained_selection"))
    return pd.DataFrame(rows)


def coefficient_rows(method, outer, C, details):
    coefficient = np.asarray(details["model_coefficients"])
    mean, scale = np.asarray(details["scaler_mean"]), np.asarray(details["scaler_scale"])
    rows = [dict(method=method, outer_fold=outer, C=float(C), feature="intercept",
                 standardized=details["intercept"],
                 unscaled=float(details["intercept"]-np.dot(coefficient, mean/scale)))]
    for name, value, unit in zip(details["feature_names"], coefficient, coefficient/scale):
        rows.append(dict(method=method, outer_fold=outer, C=float(C), feature=name,
                         standardized=float(value), unscaled=float(unit)))
    return rows


def validate(frame, cues, out, group="expID", bootstrap=5000):
    group = {"pair": "expID", "track": "pair_track"}.get(group, group)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    label = "pair" if group == "expID" else "track"
    y = frame.observed.to_numpy(int)
    probabilities = {method: np.full(len(frame), np.nan) for method in METHODS}
    assignments, tuning, membership, selections, coefficients, preprocessing = [], [], [], [], [], []
    for outer, (train, test) in enumerate(f.make_splits(frame, group, n_splits=5), 1):
        a, b = frame.iloc[train].reset_index(drop=True), frame.iloc[test].reset_index(drop=True)
        inner, inner_membership = select_inner(a, cues[train], group)
        inner["outer_fold"], inner_membership["outer_fold"] = outer, outer
        tuning.append(inner)
        membership.append(inner_membership)
        for method in METHODS:
            best = choose(inner, method)
            prediction, details = fit_predict(a, b, y[train], cues[train], cues[test], method, best.C)
            probabilities[method][test] = prediction
            selections.append(dict(method=method, outer_fold=outer, candidate=method,
                C=float(best.C), inner_brier=float(best.inner_brier),
                inner_log_loss=float(best.inner_log_loss), n_train=len(train), n_test=len(test),
                train_groups=int(a[group].nunique()), test_groups=int(b[group].nunique()),
                feature_count=details["feature_count"],
                behavior_coefficient_count_including_intercept=details[
                    "behavior_coefficient_count_including_intercept"]))
            coefficients.extend(coefficient_rows(method, outer, best.C, details))
            preprocessing.append(dict(method=method, outer_fold=outer, C=float(best.C), **details))
        for i in test:
            row = frame.iloc[i]
            assignments.append(dict(source_row_1based=int(row.source_row_1based),
                expID=int(row.expID), pair_track=row.pair_track, outer_fold=outer))
        print(f"structure {label} outer fold {outer}/5 completed", flush=True)
    if any(not np.isfinite(p).all() for p in probabilities.values()):
        raise RuntimeError("Incomplete outer predictions")
    fields = ["source_row_1based", "expID", "pair_track", "Type", "CallType", "Context",
              "Distance", "Npenguins", "VocalNcallsBefore", "observed"]
    oof, assignment = frame[fields].copy(), pd.DataFrame(assignments)
    oof["outer_fold"] = oof.source_row_1based.map(assignment.set_index("source_row_1based").outer_fold)
    for method, values in probabilities.items():
        oof["p_"+method] = values
    scores, calibration = summarize(oof)
    comparisons = bootstrap_comparisons(oof, group, bootstrap, SEED+(group == "pair_track"))
    tables = dict(oof=oof, outer_folds=assignment, inner_folds=pd.concat(membership, ignore_index=True),
        inner_scores=pd.concat(tuning, ignore_index=True), selections=pd.DataFrame(selections),
        coefficients=pd.DataFrame(coefficients), scores=scores, calibration=calibration,
        paired_differences=comparisons)
    for name, table in tables.items():
        table.to_csv(out/(name+".csv"), index=False, float_format="%.12g", lineterminator="\n")
    (out/"outer_preprocessing.json").write_text(json.dumps(preprocessing, indent=2),
                                              encoding="utf-8", newline="\n")
    return tables


def verify_free_replay(oof, selections, legacy_folder):
    """Require the frozen free-model OOF and C choices to match the old base."""
    legacy_folder = Path(legacy_folder)
    reference = pd.read_csv(legacy_folder/"oof.csv").sort_values("source_row_1based").reset_index(drop=True)
    current = oof.sort_values("source_row_1based").reset_index(drop=True)
    for column in ("source_row_1based", "expID", "outer_fold", "observed"):
        np.testing.assert_array_equal(current[column], reference[column])
    saved = reference.p_base.to_numpy(float)
    # Compare the stored decimal precision rather than CSV parser-specific
    # last-bit differences in binary float reconstruction.
    formatted = np.array([f"{p:.12g}" for p in current.p_free])
    np.testing.assert_array_equal(formatted, np.array([f"{p:.12g}" for p in saved]))
    old_selection = pd.read_csv(legacy_folder/"selections.csv")
    old = old_selection[old_selection.method.eq("base")].sort_values("outer_fold")
    new = selections[selections.method.eq("free")].sort_values("outer_fold")
    np.testing.assert_array_equal(new.C.to_numpy(), old.C.to_numpy())
    return dict(passed=True, rows=len(current), selected_C_equal=True,
        probability_csv_significant_digits=12,
        maximum_unrounded_difference=float(np.max(np.abs(current.p_free.to_numpy()-saved))),
        reference_oof_sha256=f.sha(legacy_folder/"oof.csv"),
        reference_selections_sha256=f.sha(legacy_folder/"selections.csv"))


def compression_decision(comparisons, tolerance=TOLERANCE):
    """The fixed exploratory tolerance check, separate from adoption or causality."""
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Nonnegative tolerance required")
    rows, contrasts = [], []
    labels = set(comparisons.validation)
    for label in ("pair", "track"):
        if label not in labels:
            continue
        block = comparisons[comparisons.validation.eq(label)]
        for subset in ("all", "natural"):
            chosen = block[block.method.eq("acoustic") & block.reference.eq("free") &
                           block.subset.eq(subset)]
            brier = chosen[chosen.metric.eq("brier")]
            logloss = chosen[chosen.metric.eq("log_loss")]
            if len(brier) != 1 or len(logloss) != 1:
                raise ValueError("Incomplete acoustic-free decision comparison")
            b, l = brier.iloc[0], logloss.iloc[0]
            rows.append(dict(validation=label, subset=subset, brier_difference=float(b.difference),
                brier_lower=float(b.lower), brier_upper=float(b.upper),
                log_loss_difference=float(l.difference),
                log_loss_direction_conflict=bool(b.difference < 0 and l.difference > 0)))
        for reference in ("compact", "quadratic"):
            for row in block[block.method.eq("acoustic") & block.reference.eq(reference) &
                             block.subset.isin(["all", "natural"])].to_dict("records"):
                contrasts.append({k: row[k] for k in ("validation", "subset", "reference",
                                                      "metric", "difference", "lower", "upper")})
    if any(r["brier_difference"] > tolerance for r in rows):
        status = "not_satisfied"
    elif labels != {"pair", "track"}:
        status = "incomplete_validation"
    elif all(r["brier_upper"] <= tolerance for r in rows if r["subset"] == "all"):
        status = "satisfied"
    else:
        status = "uncertain"
    return dict(compression_tolerance_status=status, practical_brier_tolerance=float(tolerance),
        checks=rows, compact_and_matched_dimension_contrasts=contrasts,
        any_log_loss_direction_conflict=any(r["log_loss_direction_conflict"] for r in rows),
        log_loss_worse_in_any_reported_subset=any(r["log_loss_difference"] > 0 for r in rows),
        behavior_coefficients_including_intercept={m: len(feature_names(m))+1 for m in METHODS},
        upstream_M7_curve_count=9, upstream_M7_parameter_count=27,
        unconditional_adoption_recommended=False, changed_production_model=False,
        scope="exploratory fixed-OOF compression tolerance; not confirmatory noninferiority or auditory calibration",
        interpretation="F is determined by call type and distance; matched curvature does not identify an acoustic causal mechanism")


def run(data, curves, out=DEFAULT_OUT, bootstrap=5000, validation="both", reference=None):
    if validation not in ("pair", "track", "both"):
        raise ValueError("Unknown validation scheme")
    if not isinstance(bootstrap, (int, np.integer)) or bootstrap < 1:
        raise ValueError("Positive integer bootstrap draws required")
    data, curves, out = Path(data).resolve(), Path(curves).resolve(), Path(out).resolve()
    allowed = (ROOT/"results/q2/structure_decision").resolve()
    if not out.is_relative_to(allowed) or out == allowed:
        raise ValueError("Use a dedicated output subdirectory within results/q2/structure_decision")
    reference = Path(reference).resolve() if reference is not None else ROOT/"results/q2/functional"
    protocol = Path(__file__).with_name("STRUCTURE_DECISION_PROTOCOL.md")
    inputs = dict(behavior_inputs=data, source_manifest=data.with_name("source.json"),
                  frozen_curve_parameters=curves, protocol=protocol,
                  original_functional_manifest=reference/"manifest.json")
    labels = [x for x in ("pair", "track") if validation in ("both", x)]
    for label in labels:
        inputs[label+"_reference_oof"] = reference/label/"oof.csv"
        inputs[label+"_reference_selections"] = reference/label/"selections.csv"
    before = {name: f.sha(path) for name, path in inputs.items()}
    frame = f.read_inputs(data)
    cues = f.FrozenM7(curves).evaluate(frame)
    out.mkdir(parents=True, exist_ok=True)
    frozen_table = frame[["source_row_1based", "expID", "Type", "CallType", "Distance"]].copy()
    for j, metric in enumerate(f.METRICS):
        frozen_table["M7_"+metric] = cues[:, j]
    frozen_table["acoustic"] = design(frame, cues, "acoustic")[:, -1]
    frozen_table["quadratic"] = design(frame, cues, "quadratic")[:, -1]
    frozen_table.to_csv(out/"frozen_cue_values.csv", index=False, float_format="%.12g", lineterminator="\n")
    score_tables, differences, replay = [], [], {}
    written = [out/"frozen_cue_values.csv", out/"scores.csv", out/"paired_differences.csv",
               out/"free_replay.json", out/"decision.json"]
    for label in labels:
        group = "expID" if label == "pair" else "pair_track"
        tables = validate(frame, cues, out/label, group, bootstrap)
        replay[label] = verify_free_replay(tables["oof"], tables["selections"], reference/label)
        scores, paired = tables["scores"].copy(), tables["paired_differences"].copy()
        scores["validation"], paired["validation"] = label, label
        score_tables.append(scores)
        differences.append(paired)
        written.extend(out/label/(name+".csv") for name in tables)
        written.append(out/label/"outer_preprocessing.json")
    pd.concat(score_tables, ignore_index=True).to_csv(out/"scores.csv", index=False,
                                                     float_format="%.12g", lineterminator="\n")
    comparisons = pd.concat(differences, ignore_index=True)
    comparisons.to_csv(out/"paired_differences.csv", index=False, float_format="%.12g", lineterminator="\n")
    (out/"free_replay.json").write_text(json.dumps(replay, indent=2), encoding="utf-8", newline="\n")
    (out/"decision.json").write_text(json.dumps(compression_decision(comparisons), indent=2),
                                      encoding="utf-8", newline="\n")
    if before != {name: f.sha(path) for name, path in inputs.items()}:
        raise RuntimeError("A frozen input or prior result changed during analysis")
    code = [Path(__file__), Path(f.__file__), ROOT/"q2/fusion_models.py", ROOT/"q2/models.py"]
    manifest = dict(version="q2-structure-replacement-v1", validation=validation,
        input_hashes=before, input_paths={name: str(path) for name, path in inputs.items()},
        code_hashes={p.relative_to(ROOT).as_posix(): f.sha(p) for p in code},
        output_sha256={p.relative_to(out).as_posix(): f.sha(p) for p in written},
        python=platform.python_version(), packages=dict(numpy=np.__version__, pandas=pd.__version__,
            scipy=scipy.__version__, scikit_learn=sklearn.__version__),
        methods=list(METHODS), C_values=list(CS), features={m: feature_names(m) for m in METHODS},
        rows=len(frame), pairs=int(frame.expID.nunique()), natural_tracks=int(frame.pair_track.nunique()),
        target="VocalNcalls > VocalNcallsBefore", events=int(frame.observed.sum()),
        outer_folds=5, inner_folds=4, bootstrap_draws=int(bootstrap),
        bootstrap_seed_pair=SEED, bootstrap_seed_track=SEED+1,
        input_unchanged=True, changed_production_model=False, free_model_replay_passed=True,
        residualization="none", control_acoustic_input="raw zero; training StandardScaler may center this value",
        scope="exploratory frozen acoustic representation replacement on previously examined Data02",
        uncertainty="paired fixed-OOF cluster composition; no refitting or selection uncertainty")
    (out/"manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                      encoding="utf-8", newline="\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).with_name("data")/"behavior_inputs.csv")
    parser.add_argument("--curves", type=Path, default=ROOT/"results/q2/fusion/fitted_parameters.json")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--reference", type=Path, default=ROOT/"results/q2/functional")
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--validation", choices=["pair", "track", "both"], default="both")
    args = parser.parse_args()
    result = run(args.data, args.curves, args.out, args.bootstrap, args.validation, args.reference)
    print(json.dumps(dict(output=str(args.out), validation=result["validation"],
                          free_model_replay_passed=result["free_model_replay_passed"])))


if __name__ == "__main__":
    main()
