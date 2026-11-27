"""Bounded, grouped Q1 comparisons with distinct acoustic and table-protocol tasks.

The 12-column acoustic expression follows Zeta-li/penguin-calls-at-sea,
bcf258a9a275dcfa20fe09f28d15f8ea1c6b1697, v5/第五版实验/classical.py.
Fixed tree settings follow its sevencheck 77bf51fc516bc3f1572694007a6855061c15da22
q12.py control. This module reimplements the frozen study in PROTOCOL.md; it does
not import or overwrite either historical implementation. All uncertainty below
is conditional on the saved predictions from previously explored dates.
"""

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from q1.data import CLASSES, FEATURES


SEED = 20261126
NAMES = np.asarray(CLASSES)
PROB = [f"p_{name}" for name in CLASSES]
C_VALUES = (.1, 1., 10.)
TREE_MODELS = ("A_common", "A_order", "A_detuning", "A_harmonic", "A_full",
               "B_flags", "B_common_flags", "B_common_flags_values")
MODELS = (*TREE_MODELS, "A_additive")
CONTRASTS = (
    ("A_order", "A_common"), ("A_detuning", "A_common"),
    ("A_harmonic", "A_common"), ("A_full", "A_common"),
    ("A_harmonic", "A_order"), ("A_full", "A_harmonic"),
    ("A_additive", "A_full"), ("B_common_flags", "A_common"),
    ("B_common_flags_values", "B_common_flags"),
    ("B_flags", "B_common_flags_values"),
)
COORDINATES = ("log_duration", "log_f01", "log_peak_over_f01",
               "log_q50_over_f01", "log_q75_over_q25", "quartile_position",
               "integer_harmonic_deviation")


def write(out, name, records):
    frame = records if isinstance(records, pd.DataFrame) else pd.DataFrame(records)
    frame.to_csv(Path(out) / name, index=False, float_format="%.12g")


def expressions(data):
    """Deterministic, single-row expressions; no learned data-wide statistics."""
    raw = data[list(FEATURES)].to_numpy(float)
    if not np.isfinite(raw).all() or not (raw > 0).all():
        raise ValueError("Common measurements must be finite and positive.")
    duration, f0, peak, q25, q50, q75 = raw.T
    if not ((q25 <= q50) & (q50 <= q75)).all():
        raise ValueError("Invalid quartile order.")
    common = np.log(raw)
    width = np.maximum(q75 - q25, 1.)
    ratio = peak / f0
    order = np.log(ratio)
    detuning = np.abs(ratio - np.rint(ratio))
    extra = np.column_stack((order, detuning, np.log(q75/q25),
                             np.log(q50/f0), (q50-q25)/width, (peak-q25)/width))
    flags = data[["F02", "PulseRate"]].notna().to_numpy(float)
    values = data[["F02", "PulseRate"]].to_numpy(float)
    if not np.isfinite(values[~np.isnan(values)]).all() or not (values[~np.isnan(values)] > 0).all():
        raise ValueError("Observed optional values must be finite and positive.")
    coordinates = np.column_stack((np.log(duration), np.log(f0), order,
                                   np.log(q50/f0), np.log(q75/q25),
                                   (q50-q25)/width, detuning))
    return {
        "A_common": common,
        "A_order": np.column_stack((common, order)),
        "A_detuning": np.column_stack((common, detuning)),
        "A_harmonic": np.column_stack((common, order, detuning)),
        "A_full": np.column_stack((common, extra)),
        "A_additive": coordinates,
        "B_flags": flags,
        "B_common_flags": np.column_stack((common, flags)),
        "optional_raw_values": values,
    }


def optional_table_matrix(base, values, train):
    """Only training observations define numerical placeholders for missing data.

    The presence flags remain explicit. These placeholders are encoding for the
    existing measurement protocol, not recovered biological F02/PR measurements.
    """
    train_values = values[train]
    if np.isnan(train_values).all(axis=0).any():
        raise ValueError("Training fold has no measured optional value in a column.")
    medians = np.nanmedian(train_values, axis=0)
    filled = np.where(np.isnan(values), medians[None, :], values)
    return np.column_stack((base, np.log(filled))), medians


def class_prior(y):
    counts = np.bincount(y, minlength=3)
    if np.any(counts == 0):
        raise ValueError("A training split omits a class; do not silently change the task.")
    return counts / counts.sum()


def additive_pipeline(c):
    basis = ColumnTransformer([
        ("ratio", SplineTransformer(n_knots=3, degree=2, include_bias=False,
                                   extrapolation="linear"), [2]),
        ("linear", "passthrough", [0, 1, 3, 4, 5, 6]),
    ], verbose_feature_names_out=True)
    return Pipeline([
        ("basis", basis), ("scale", StandardScaler()),
        ("classifier", LogisticRegression(C=c, solver="lbfgs", penalty="l2",
                                          multi_class="multinomial", max_iter=5000,
                                          random_state=SEED)),
    ])


def negative_log_loss(y, p):
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1.)).mean())


def check_probabilities(p, n):
    if p.shape != (n, 3) or not np.isfinite(p).all() or (p < 0).any():
        raise AssertionError("Invalid three-class probability matrix.")
    np.testing.assert_allclose(p.sum(axis=1), 1., rtol=0, atol=1e-10)


def _audit_record(data, dates, y, validation, held, model, stage, train, test,
                  medians=None, c=None, inner_fold=None):
    if set(train) & set(test) or set(dates[train]) & set(dates[test]):
        raise AssertionError("Training and test recording dates must not overlap.")
    prior = class_prior(y[train])
    return dict(validation=validation, held=held, model=model, stage=stage,
                inner_fold=inner_fold, C=c, n_train=len(train), n_test=len(test),
                train_row_ids=json.dumps(data.row_id.iloc[train].tolist()),
                test_row_ids=json.dumps(data.row_id.iloc[test].tolist()),
                train_dates=json.dumps(sorted(set(dates[train]))),
                test_dates=json.dumps(sorted(set(dates[test]))),
                train_prior_flat=prior[0], train_prior_mod=prior[1], train_prior_tv=prior[2],
                median_F02=medians[0] if medians is not None else np.nan,
                median_PulseRate=medians[1] if medians is not None else np.nan,
                imputation_scope="outer_training_observed_raw_values" if medians is not None else "none")


def _fit_additive(x, y, train, test, c):
    model = additive_pipeline(c)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(x[train], y[train])
    np.testing.assert_array_equal(model.named_steps["classifier"].classes_, np.arange(3))
    p = model.predict_proba(x[test])
    check_probabilities(p, len(test))
    return model, p


def _prepare_additive_fold(x, y, train, test):
    """Fit the C-independent transforms on this training fold only.

    The returned arrays live only in the enclosing outer fold. No fitted
    transformer or array is reused across recording-date boundaries.
    """
    preprocessing = Pipeline(additive_pipeline(C_VALUES[0]).steps[:-1])
    tx = preprocessing.fit_transform(x[train], y[train])
    vx = preprocessing.transform(x[test])
    return tx, vx


def _fit_prepared_additive(tx, train_y, vx, c):
    classifier = clone(additive_pipeline(c).named_steps["classifier"])
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        classifier.fit(tx, train_y)
    np.testing.assert_array_equal(classifier.classes_, np.arange(3))
    p = classifier.predict_proba(vx)
    check_probabilities(p, len(vx))
    return p


def grouped_predictions(data):
    """Produce complete outer-fold predictions for all frozen candidates."""
    data = data.reset_index(drop=True)
    y = pd.Categorical(data.CallType, categories=CLASSES).codes.astype(int)
    if (y < 0).any() or data.row_id.duplicated().any():
        raise ValueError("Unexpected labels or duplicate row IDs.")
    dates = pd.to_datetime(data.Date, format="%d/%m/%Y").dt.strftime("%Y-%m-%d").to_numpy()
    x = expressions(data)
    idx = np.arange(len(data))
    early = np.array([day.startswith("2021-") for day in dates])
    later = np.array([day.startswith("2022-") for day in dates])
    if not np.all(early | later) or not early.any() or not later.any():
        raise ValueError("Chronological check is frozen to 2021 -> 2022.")
    splits = [("date_holdout", day, idx[dates != day], idx[dates == day])
              for day in np.unique(dates)]
    splits.append(("year_forward", "2022", idx[early], idx[later]))
    predictions, folds, audits, tuning, coefficients, knots = [], [], [], [], [], []
    for validation, held, train, test in splits:
        prior = class_prior(y[train])
        for role, subset in (("train", train), ("test", test)):
            for i in subset:
                folds.append(dict(validation=validation, held=held, role=role,
                                  row_id=int(data.row_id.iloc[i]), date=dates[i], actual=NAMES[y[i]]))
        for name in MODELS:
            medians, chosen_c = None, None
            if name == "A_additive":
                inner_splits = list(GroupKFold(n_splits=4).split(train, y[train], dates[train]))
                # Only C varies below; preparing each inner fold once preserves
                # its fitted basis/scaling while avoiding three identical fits.
                prepared = [_prepare_additive_fold(x[name], y, train[sub], train[val])
                            for sub, val in inner_splits]
                candidates = []
                for c in C_VALUES:
                    inner_p = np.empty((len(train), 3))
                    seen = np.zeros(len(train), dtype=int)
                    for number, (sub, val) in enumerate(inner_splits, 1):
                        inner_train, inner_test = train[sub], train[val]
                        audits.append(_audit_record(data, dates, y, validation, held, name,
                                                    "inner_tuning", inner_train, inner_test,
                                                    c=c, inner_fold=number))
                        tx, vx = prepared[number - 1]
                        inner_p[val] = _fit_prepared_additive(tx, y[inner_train], vx, c)
                        seen[val] += 1
                    if not np.all(seen == 1):
                        raise AssertionError("Each inner-training record needs one held-out prediction.")
                    loss = negative_log_loss(y[train], inner_p)
                    candidates.append((loss, c))
                    tuning.append(dict(validation=validation, held=held, C=c,
                                       inner_log_loss=loss, n_inner_predictions=len(train)))
                _, chosen_c = min(candidates)
                model, p = _fit_additive(x[name], y, train, test, chosen_c)
                feature_names = model.named_steps["basis"].get_feature_names_out(COORDINATES)
                coef = model.named_steps["classifier"]
                # Coefficients are in training-standardized basis coordinates. Correlated
                # basis terms and multinomial reference freedom preclude causal reading.
                for k, label in enumerate(CLASSES):
                    coefficients.append(dict(validation=validation, held=held, C=chosen_c,
                                             call=label, basis="intercept", coefficient=coef.intercept_[k],
                                             basis_mean=0., basis_scale=1.))
                    for j, term in enumerate(feature_names):
                        coefficients.append(dict(validation=validation, held=held, C=chosen_c,
                            call=label, basis=term, coefficient=coef.coef_[k, j],
                            basis_mean=model.named_steps["scale"].mean_[j],
                            basis_scale=model.named_steps["scale"].scale_[j]))
                transformer = model.named_steps["basis"].named_transformers_["ratio"]
                knots.append(dict(validation=validation, held=held, C=chosen_c,
                                  spline_knots=json.dumps(transformer.bsplines_[0].t.tolist()),
                                  training_log_ratio_min=float(x[name][train, 2].min()),
                                  training_log_ratio_max=float(x[name][train, 2].max())))
            else:
                matrix = x.get(name)
                if name == "B_common_flags_values":
                    matrix, medians = optional_table_matrix(x["B_common_flags"], x["optional_raw_values"], train)
                model = ExtraTreesClassifier(n_estimators=128, min_samples_leaf=5,
                                             max_features=1., random_state=SEED, n_jobs=1)
                model.fit(matrix[train], y[train])
                np.testing.assert_array_equal(model.classes_, np.arange(3))
                p = .98 * model.predict_proba(matrix[test]) + .02 * prior
            audits.append(_audit_record(data, dates, y, validation, held, name,
                                        "outer_fit", train, test, medians=medians, c=chosen_c))
            check_probabilities(p, len(test))
            for rule in ("ordinary", "balanced"):
                decision = (p / prior if rule == "balanced" else p).argmax(axis=1)
                for i, prob, label in zip(test, p, decision):
                    predictions.append(dict(validation=validation, task=name[0], model=name, rule=rule,
                        held=held, row_id=int(data.row_id.iloc[i]), date=dates[i],
                        actual=NAMES[y[i]], predicted=NAMES[label],
                        **dict(zip(PROB, prob)),
                        **dict(zip(["train_prior_"+c for c in CLASSES], prior))))
    frame = pd.DataFrame(predictions)
    for (validation, model, rule), group in frame.groupby(["validation", "model", "rule"]):
        expected = set(data.row_id if validation == "date_holdout" else data.row_id[later])
        if set(group.row_id) != expected or group.row_id.duplicated().any():
            raise AssertionError(f"Incomplete/duplicated outer predictions for {validation}/{model}/{rule}")
    return frame, folds, audits, tuning, coefficients, knots


def summarise(predictions):
    scores, calibration = [], []
    for (validation, task, model, rule), g in predictions.groupby(["validation", "task", "model", "rule"]):
        y = pd.Categorical(g.actual, categories=CLASSES).codes
        pred = pd.Categorical(g.predicted, categories=CLASSES).codes
        p = g[PROB].to_numpy()
        hits = pred == y
        recall = [(hits[y == k]).mean() for k in range(3)]
        weights = 1. / g.groupby("date").date.transform("size").to_numpy()
        date_recall = [np.average(hits[y == k], weights=weights[y == k]) for k in range(3)]
        losses = -np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1.))
        scores.append(dict(validation=validation, task=task, model=model, rule=rule, n=len(g),
            accuracy=hits.mean(), balanced_accuracy=np.mean(recall),
            macro_f1=f1_score(y, pred, labels=np.arange(3), average="macro", zero_division=0),
            log_loss=losses.mean(), brier=np.square(p-np.eye(3)[y]).sum(axis=1).mean(),
            flat_recall=recall[0], mod_recall=recall[1], tv_recall=recall[2],
            tv_precision=float((y[pred == 2] == 2).mean()) if (pred == 2).any() else np.nan,
            tv_hits=int(((pred == 2) & (y == 2)).sum()), tv_predicted=int((pred == 2).sum()),
            date_accuracy=np.average(hits, weights=weights),
            date_balanced_accuracy=np.mean(date_recall),
            date_log_loss=np.average(losses, weights=weights)))
        if rule == "ordinary":
            for k, label in enumerate(CLASSES):
                for low in np.arange(0., 1., .2):
                    high = low + .2
                    selected = (p[:, k] >= low) & ((p[:, k] <= high) if high >= 1.-1e-10 else (p[:, k] < high))
                    calibration.append(dict(validation=validation, task=task, model=model,
                        probability_type="unadjusted", call=label, bin_low=low, bin_high=high,
                        n=int(selected.sum()), mean_probability=p[selected, k].mean() if selected.any() else np.nan,
                        observed_fraction=(y[selected] == k).mean() if selected.any() else np.nan))
    return pd.DataFrame(scores), pd.DataFrame(calibration)


def paired_comparisons(predictions, draws):
    """Date-cluster reweighting of fixed OOF predictions, not full refit intervals."""
    rng = np.random.default_rng(SEED + 31)
    records = []
    for validation, part in predictions.groupby("validation"):
        reference = part[(part.model == "A_common") & (part.rule == "ordinary")].sort_values("row_id")
        y = pd.Categorical(reference.actual, categories=CLASSES).codes
        group, days = pd.factorize(reference.date, sort=True)
        cluster = rng.multinomial(len(days), np.full(len(days), 1./len(days)), size=draws)
        row_weights = cluster[:, group]
        class_denominator = row_weights @ np.eye(3)[y]
        valid = (class_denominator > 0).all(axis=1)
        if not valid.any():
            raise AssertionError("No bootstrap sample contains all classes.")
        cache = {}
        for (model, rule), rows in part.groupby(["model", "rule"]):
            rows = rows.sort_values("row_id")
            for field in ("row_id", "date", "actual"):
                np.testing.assert_array_equal(rows[field], reference[field])
            p = rows[PROB].to_numpy()
            correct = (rows.actual == rows.predicted).to_numpy()
            losses = -np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1.))
            hit_matrix = np.eye(3)[y] * correct[:, None]
            ba = np.mean([correct[y == k].mean() for k in range(3)])
            ba_draws = (row_weights[valid] @ hit_matrix / class_denominator[valid]).mean(axis=1)
            loss_draws = row_weights[valid] @ losses / row_weights[valid].sum(axis=1)
            cache[(model, rule)] = (ba, losses.mean(), ba_draws, loss_draws)
        for rule in ("ordinary", "balanced"):
            for model, baseline in CONTRASTS:
                new, old = cache[(model, rule)], cache[(baseline, rule)]
                ba_difference = new[2] - old[2]
                loss_difference = new[3] - old[3]
                records.append(dict(validation=validation, model=model, reference=baseline,
                    task_comparison=f"{model[0]}_versus_{baseline[0]}", rule=rule,
                    delta_ba=new[0]-old[0], delta_ba_lower=np.quantile(ba_difference,.025),
                    delta_ba_upper=np.quantile(ba_difference,.975),
                    delta_logloss=new[1]-old[1], delta_logloss_lower=np.quantile(loss_difference,.025),
                    delta_logloss_upper=np.quantile(loss_difference,.975),
                    bootstrap_draws=draws, bootstrap_valid=int(valid.sum()), dates=len(days),
                    interval_scope="fixed_OOF_date_composition_exploratory"))
    return pd.DataFrame(records)


def run(data: pd.DataFrame, out: Path, bootstrap_draws=2000) -> dict:
    """Run the frozen models; write a separate, reproducible result bundle."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    predictions, folds, audits, tuning, coefficients, knots = grouped_predictions(data)
    scores, calibration = summarise(predictions)
    comparisons = paired_comparisons(predictions, bootstrap_draws)
    for name, value in (("predictions.csv", predictions), ("folds.csv", folds),
                        ("fitting_audit.csv", audits), ("additive_tuning.csv", tuning),
                        ("additive_coefficients.csv", coefficients), ("additive_knots.csv", knots),
                        ("scores.csv", scores), ("calibration.csv", calibration),
                        ("comparisons.csv", comparisons)):
        write(out, name, value)
    summary = {"models": list(MODELS), "prediction_rows": len(predictions),
               "score_rows": len(scores), "outer_splits": 17, "bootstrap_draws": bootstrap_draws,
               "all_outer_groups_disjoint": True, "optional_imputation": "training_only_raw_median_then_log",
               "brier_definition": "mean sum over three classes of squared probability error",
               "class_order": list(CLASSES), "probability_scores_use_unadjusted_probabilities": True,
               "date_sensitivity": "row weight 1/n_recordings_on_date; class recall reweighted separately",
               "exploratory_reused_dates": True, "scores_path": "scores.csv"}
    (out / "models_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    return summary
