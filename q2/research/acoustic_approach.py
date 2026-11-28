"""Frozen acoustic structure for the fixed 23-event approach target.

The four logistic designs and their nested fitting are reused unchanged from
structure.py. Training-only rate references do not participate in C selection.
"""
import argparse
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.metrics import average_precision_score

from . import functional as f
from . import structure as s

ROOT = Path(__file__).resolve().parents[2]
MODEL_METHODS = s.METHODS
METHODS = (*MODEL_METHODS, "global_rate", "type_rate")
COMPARISONS = (*s.COMPARISONS, ("acoustic", "type_rate"), ("compact", "type_rate"),
               ("acoustic", "global_rate"), ("compact", "global_rate"))
TOLERANCE, GAIN = .002, .002
DEFAULT_OUT = ROOT/"results/q2/acoustic_approach"


def read_inputs(path):
    """Validate the original snapshot first; retarget only the in-memory copy."""
    frame = f.read_inputs(path)
    if "ApproachYesNo" not in frame:
        raise ValueError("Original approach flag is required")
    values = pd.to_numeric(frame.ApproachYesNo, errors="raise").to_numpy(float)
    if not np.isfinite(values).all() or not np.isin(values, [0, 1]).all():
        raise ValueError("ApproachYesNo must be an observed binary flag")
    natural = frame.Type.eq("call").to_numpy()
    if (len(frame), frame.expID.nunique(), int(values.sum()),
        int(values[natural].sum()), int(values[~natural].sum())) != (278, 139, 23, 23, 0):
        raise ValueError("Expected 23 approach flags, all on the 139 natural stimuli")
    frame = frame.copy()
    frame["original_net_vocal"] = frame.observed.to_numpy(int)
    frame["observed"] = values.astype(int)
    return frame


def fit_rates(train):
    """Jeffreys-smoothed global and natural/control probabilities, training only."""
    y = train.observed.to_numpy(float)
    if not len(y) or not np.isfinite(y).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Observed binary training outcomes required")
    if set(train.Type) != {"call", "control"}:
        raise ValueError("Rate references require natural and control training rows")
    records = [dict(reference="global_rate", stratum="all", n_train=len(y),
                    n_events=int(y.sum()), probability=float((y.sum()+.5)/(len(y)+1)))]
    for kind in ("call", "control"):
        values = y[train.Type.eq(kind).to_numpy()]
        records.append(dict(reference="type_rate", stratum=kind, n_train=len(values),
            n_events=int(values.sum()), probability=float((values.sum()+.5)/(len(values)+1))))
    return records


def add_rate_references(oof):
    result = oof.copy()
    result["p_global_rate"], result["p_type_rate"] = np.nan, np.nan
    records = []
    for fold in sorted(result.outer_fold.unique()):
        train, test = result.outer_fold.ne(fold), result.outer_fold.eq(fold)
        rates = fit_rates(result.loc[train])
        mapping = {row["stratum"]: row["probability"] for row in rates}
        result.loc[test, "p_global_rate"] = mapping["all"]
        result.loc[test, "p_type_rate"] = result.loc[test, "Type"].map(mapping)
        records.extend(dict(outer_fold=int(fold), **row) for row in rates)
    if result[["p_global_rate", "p_type_rate"]].isna().any().any():
        raise RuntimeError("Incomplete outer-training rate predictions")
    return result, pd.DataFrame(records)


def summarize(oof):
    scores, calibration = [], []
    for subset, block in s.subsets(oof):
        y = block.observed.to_numpy(int)
        if not len(y):
            raise ValueError("Empty scoring subset")
        positive, negative = y == 1, y == 0
        for method in METHODS:
            p = block["p_"+method].to_numpy(float)
            if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
                raise ValueError("Invalid OOF probability")
            clipped = np.clip(p, 1e-15, 1-1e-15)
            brier = (p-y)**2
            logloss = -y*np.log(clipped)-(1-y)*np.log1p(-clipped)
            scores.append(dict(method=method, subset=subset, n=len(y),
                pairs=int(block.expID.nunique()), tracks=int(block.pair_track.nunique()),
                events=int(y.sum()), n_positive=int(positive.sum()), n_negative=int(negative.sum()),
                brier=float(brier.mean()), log_loss=float(logloss.mean()),
                positive_brier=float(brier[positive].mean()) if positive.any() else np.nan,
                negative_brier=float(brier[negative].mean()) if negative.any() else np.nan,
                positive_log_loss=float(logloss[positive].mean()) if positive.any() else np.nan,
                negative_log_loss=float(logloss[negative].mean()) if negative.any() else np.nan,
                average_precision=float(average_precision_score(y, p)) if positive.any() else np.nan,
                mean_prediction=float(p.mean()), observed_rate=float(y.mean()),
                calibration_bias=float(p.mean()-y.mean())))
            buckets = np.minimum((p*5).astype(int), 4)
            for bucket in range(5):
                take = buckets == bucket
                calibration.append(dict(method=method, subset=subset, bin=bucket,
                    lower=bucket/5, upper=(bucket+1)/5, n=int(take.sum()),
                    n_positive=int(y[take].sum()),
                    observed_rate=float(y[take].mean()) if take.any() else np.nan,
                    mean_prediction=float(p[take].mean()) if take.any() else np.nan))
    return pd.DataFrame(scores), pd.DataFrame(calibration)


def bootstrap_comparisons(oof, group="expID", draws=5000, seed=f.SEED):
    """Fixed OOF contrasts, with no fitting or extra choice in the resamples."""
    if not isinstance(draws, (int, np.integer)) or draws < 1:
        raise ValueError("Positive integer bootstrap draws required")
    group = {"pair": "expID", "track": "pair_track"}.get(group, group)
    rng, rows = np.random.default_rng(seed), []
    for subset, block in s.subsets(oof):
        groups, codes = np.unique(block[group].astype(str), return_inverse=True)
        if not len(groups):
            raise ValueError("Empty scoring subset")
        weights = rng.multinomial(len(groups), np.full(len(groups), 1/len(groups)), size=draws)
        denominator = weights @ np.bincount(codes)
        y, losses = block.observed.to_numpy(float), {}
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


def decision(comparisons, tolerance=TOLERANCE, gain=GAIN):
    """The two prospectively fixed, exploratory criteria for this 23-event task."""
    if not np.isfinite(tolerance) or not np.isfinite(gain) or tolerance < 0 or gain < 0:
        raise ValueError("Nonnegative finite decision margins required")
    labels = set(comparisons.validation)
    if not labels or not labels.issubset({"pair", "track"}):
        raise ValueError("Expected pair and/or track validation")
    checks = []
    for label in ("pair", "track"):
        if label not in labels:
            continue
        block = comparisons[comparisons.validation.eq(label) & comparisons.subset.eq("natural")]
        def row(reference, metric):
            found = block[block.method.eq("acoustic") & block.reference.eq(reference) & block.metric.eq(metric)]
            if len(found) != 1:
                raise ValueError("Incomplete natural-stimulus decision comparison")
            result = found.iloc[0]
            if not np.isfinite([result.difference, result.lower, result.upper]).all():
                raise ValueError("Nonfinite decision comparison")
            return result
        b, l, r = row("compact", "brier"), row("compact", "log_loss"), row("type_rate", "brier")
        checks.append(dict(validation=label, subset="natural", brier_difference=float(b.difference),
            brier_lower=float(b.lower), brier_upper=float(b.upper),
            log_loss_difference=float(l.difference), brier_vs_type_rate=float(r.difference),
            brier_point_above_tolerance=bool(b.difference > tolerance),
            log_loss_worse=bool(l.difference > 0)))
    complete = labels == {"pair", "track"}
    lookup = {row["validation"]: row for row in checks}
    criteria = dict(
        both_validation_schemes_available=complete,
        pair_natural_brier_gain_at_least_margin=bool("pair" in lookup and lookup["pair"]["brier_difference"] <= -gain),
        pair_natural_brier_interval_upper_below_zero=bool("pair" in lookup and lookup["pair"]["brier_upper"] < 0),
        track_natural_brier_improves=bool("track" in lookup and lookup["track"]["brier_difference"] < 0),
        both_natural_log_losses_not_worse=bool(complete and all(x["log_loss_difference"] <= 0 for x in checks)),
        both_natural_briers_not_above_type_rate=bool(complete and all(x["brier_vs_type_rate"] <= 0 for x in checks)))
    clear_gain = all(criteria.values())
    if any(x["brier_point_above_tolerance"] or x["log_loss_worse"] for x in checks):
        maintenance = "not_satisfied_with_cost"
    elif not complete:
        maintenance = "incomplete_validation"
    elif all(x["brier_upper"] <= tolerance for x in checks):
        maintenance = "satisfied"
    else:
        maintenance = "uncertain"
    contrasts = comparisons[comparisons.method.eq("acoustic") & comparisons.subset.eq("natural") &
        comparisons.reference.isin(["free", "quadratic", "global_rate"])].to_dict("records")
    fields = ["validation", "reference", "metric", "difference", "lower", "upper"]
    return dict(target="ApproachYesNo == 1", total_events=23, primary_scoring_subset="natural",
        clear_gain_status="satisfied" if clear_gain else "not_satisfied" if complete else "incomplete_validation",
        clear_exploratory_gain=clear_gain, clear_gain_criteria=criteria,
        precision_maintenance_status=maintenance, precision_maintenance_satisfied=maintenance == "satisfied",
        practical_brier_gain=float(gain), practical_brier_tolerance=float(tolerance), checks=checks,
        secondary_natural_contrasts=[{key: row[key] for key in fields} for row in contrasts],
        unconditional_adoption_recommended=False, changed_production_model=False,
        Q3_joint_replacement_tested=False, old_net_vocal_conclusion_changed=False,
        scope="exploratory binary approach prediction on previously examined Data02; no joint-model, causal or auditory calibration claim")


def validate(frame, cues, out, group="expID", bootstrap=5000):
    group = {"pair": "expID", "track": "pair_track"}.get(group, group)
    out = Path(out)
    # Exactly one nested fit of the four fixed candidates. Their saved scaler,
    # coefficients, C selections and inner memberships remain unchanged below.
    tables = s.validate(frame, cues, out, group, bootstrap)
    oof = tables["oof"]
    original = frame.set_index("source_row_1based")
    oof["original_net_vocal"] = oof.source_row_1based.map(original.original_net_vocal)
    oof["ApproachYesNo"] = oof.source_row_1based.map(original.ApproachYesNo)
    oof, rates = add_rate_references(oof)
    scores, calibration = summarize(oof)
    comparisons = bootstrap_comparisons(oof, group, bootstrap, f.SEED+(group == "pair_track"))
    tables.update(oof=oof, scores=scores, calibration=calibration,
                  paired_differences=comparisons, rate_references=rates)
    for name in ("oof", "scores", "calibration", "paired_differences", "rate_references"):
        tables[name].to_csv(out/(name+".csv"), index=False, float_format="%.12g", lineterminator="\n")
    return tables


def run(data, curves, out=DEFAULT_OUT, bootstrap=5000, validation="both"):
    if validation not in ("pair", "track", "both"):
        raise ValueError("Unknown validation scheme")
    if not isinstance(bootstrap, (int, np.integer)) or bootstrap < 1:
        raise ValueError("Positive integer bootstrap draws required")
    data, curves, out = Path(data).resolve(), Path(curves).resolve(), Path(out).resolve()
    if not out.is_relative_to(DEFAULT_OUT.resolve()):
        raise ValueError("Outputs must stay within results/q2/acoustic_approach")
    protocol = Path(__file__).with_name("ACOUSTIC_APPROACH_PROTOCOL.md")
    inputs = dict(behavior_inputs=data, source_manifest=data.with_name("source.json"),
                  frozen_curve_parameters=curves, protocol=protocol)
    before = {name: f.sha(path) for name, path in inputs.items()}
    frame = read_inputs(data)
    cues = f.FrozenM7(curves).evaluate(frame)
    out.mkdir(parents=True, exist_ok=True)
    audit = dict(rows=len(frame), pairs=int(frame.expID.nunique()),
        natural_tracks=int(frame.pair_track.nunique()), target="ApproachYesNo == 1",
        events=int(frame.observed.sum()), natural_events=int(frame.loc[frame.Type.eq("call"), "observed"].sum()),
        control_events=int(frame.loc[frame.Type.eq("control"), "observed"].sum()),
        original_net_vocal_events=int(frame.original_net_vocal.sum()),
        changed_source_flags=False, approach_time_used_for_target=False,
        Q3_joint_replacement_tested=False, old_net_vocal_replay_required=False,
        control_zero_events_do_not_imply_zero_population_probability=True)
    (out/"data_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8", newline="\n")
    frozen_table = frame[["source_row_1based", "expID", "Type", "CallType", "Distance",
                          "ApproachYesNo", "original_net_vocal", "observed"]].copy()
    for j, metric in enumerate(f.METRICS):
        frozen_table["M7_"+metric] = cues[:, j]
    frozen_table["acoustic"] = s.design(frame, cues, "acoustic")[:, -1]
    frozen_table["quadratic"] = s.design(frame, cues, "quadratic")[:, -1]
    frozen_table.to_csv(out/"frozen_cue_values.csv", index=False, float_format="%.12g", lineterminator="\n")
    collected = {name: [] for name in ("scores", "paired_differences", "rate_references")}
    written = [out/"data_audit.json", out/"frozen_cue_values.csv", out/"decision.json"]
    for label, group in (("pair", "expID"), ("track", "pair_track")):
        if validation not in ("both", label):
            continue
        tables = validate(frame, cues, out/label, group, bootstrap)
        for name in collected:
            table = tables[name].copy()
            table["validation"] = label
            collected[name].append(table)
        written.extend(out/label/(name+".csv") for name in tables)
        written.append(out/label/"outer_preprocessing.json")
    merged = {name: pd.concat(tables, ignore_index=True) for name, tables in collected.items()}
    for name, table in merged.items():
        table.to_csv(out/(name+".csv"), index=False, float_format="%.12g", lineterminator="\n")
        written.append(out/(name+".csv"))
    outcome = decision(merged["paired_differences"])
    (out/"decision.json").write_text(json.dumps(outcome, ensure_ascii=False, indent=2, allow_nan=False),
                                      encoding="utf-8", newline="\n")
    if before != {name: f.sha(path) for name, path in inputs.items()}:
        raise RuntimeError("A frozen input changed during the approach study")
    code = [Path(__file__), Path(s.__file__), Path(f.__file__), ROOT/"q2/fusion_models.py", ROOT/"q2/models.py"]
    manifest = dict(version="q2-acoustic-approach-v1", validation=validation,
        input_hashes=before, input_paths={name: str(path) for name, path in inputs.items()},
        code_hashes={path.relative_to(ROOT).as_posix(): f.sha(path) for path in code},
        output_sha256={path.relative_to(out).as_posix(): f.sha(path) for path in written},
        python=platform.python_version(), packages=dict(numpy=np.__version__, pandas=pd.__version__,
            scipy=scipy.__version__, scikit_learn=sklearn.__version__),
        target="ApproachYesNo == 1", events=23, natural_events=23, control_events=0,
        original_net_vocal_events=81, rows=len(frame), pairs=int(frame.expID.nunique()),
        natural_tracks=int(frame.pair_track.nunique()), primary_scoring_subset="natural",
        inner_selection_metric="all_stimulus_brier", primary_evaluation="natural_stimuli_brier",
        fitted_methods=list(MODEL_METHODS), scoring_methods=list(METHODS),
        C_values=list(f.CS), features={method: s.feature_names(method) for method in MODEL_METHODS},
        comparisons=list(COMPARISONS), rate_reference_formula="(outer-training events + .5)/(outer-training n + 1)",
        type_rate_strata=["call", "control"], rate_references_used_for_model_selection=False,
        outer_folds=5, inner_folds=4, bootstrap_draws=int(bootstrap),
        bootstrap_seed_pair=f.SEED, bootstrap_seed_track=f.SEED+1,
        input_unchanged=True, changed_production_model=False, old_net_vocal_replay_required=False,
        model_fits_reused_from_structure=True, residualization="none",
        control_acoustic_input="raw zero; training StandardScaler may center this value",
        scope="exploratory binary approach prediction; not an adoption or Q3 joint-model replacement",
        uncertainty="paired fixed-OOF cluster composition; no refitting or selection uncertainty")
    (out/"manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False),
                                      encoding="utf-8", newline="\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).with_name("data")/"behavior_inputs.csv")
    parser.add_argument("--curves", type=Path, default=ROOT/"results/q2/fusion/fitted_parameters.json")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--validation", choices=["pair", "track", "both"], default="both")
    args = parser.parse_args()
    manifest = run(args.data, args.curves, args.out, args.bootstrap, args.validation)
    print(json.dumps(dict(output=str(args.out), validation=manifest["validation"],
                          target=manifest["target"], events=manifest["events"])))


if __name__ == "__main__":
    main()
