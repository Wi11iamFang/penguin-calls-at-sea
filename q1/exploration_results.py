"""Score Q1 candidates using aligned, fixed predictions and whole-date sensitivity."""

from pathlib import Path

import numpy as np
import pandas as pd

from .data import CLASSES
from .enhanced_results import (
    BOOTSTRAP_DRAWS,
    ORIGINAL,
    PROBABILITY_COLUMNS,
    SEED,
    _scores,
    _tv_scores,
)

CLASS_METRICS = ("macro_f1", "balanced_accuracy", "accuracy")


def _date_arrays(frame, name, reference, labels, date_codes, date_count):
    rows = frame.set_index("row_id", verify_integrity=True).sort_index()
    if (
        not rows.index.equals(reference.index)
        or not np.array_equal(rows.Date, reference.Date)
        or not np.array_equal(rows.actual, reference.CallType)
    ):
        raise ValueError(f"{name}: row IDs, dates or true labels differ from Data01.")
    predictions = pd.Categorical(rows.prediction, categories=CLASSES).codes
    if (predictions < 0).any():
        raise ValueError(f"{name}: expected a valid predicted class on every row.")
    counts = np.zeros((date_count, len(CLASSES), len(CLASSES)), dtype=int)
    np.add.at(counts, (date_codes, labels, predictions), 1)

    present = set(PROBABILITY_COLUMNS).intersection(rows)
    if not present:
        return rows, counts, None
    if len(present) != len(CLASSES):
        raise ValueError(f"{name}: provide all class probabilities or hard predictions only.")
    probabilities = rows[PROBABILITY_COLUMNS].to_numpy(dtype=float)
    row_sums = probabilities.sum(axis=1)
    if (
        not np.isfinite(probabilities).all()
        or ((probabilities < 0) | (probabilities > 1)).any()
        or not np.allclose(row_sums, 1, rtol=0, atol=2e-6)
        or not np.array_equal(predictions, probabilities.argmax(axis=1))
    ):
        raise ValueError(f"{name}: invalid probabilities or inconsistent predicted labels.")
    true_prob = probabilities[np.arange(len(rows)), labels] / row_sums
    losses = -np.log(np.clip(true_prob, np.finfo(float).eps, 1))
    return rows, counts, np.bincount(date_codes, weights=losses, minlength=date_count)


def _class_rows(name, counts):
    rows = []
    for i, label in enumerate(CLASSES):
        true_positive = int(counts[i, i])
        actual = int(counts[i].sum())
        predicted = int(counts[:, i].sum())
        rows.append({
            "model": name, "class": label, "actual_n": actual, "predicted_n": predicted,
            "correct": true_positive, "false_positive": predicted - true_positive,
            "false_negative": actual - true_positive,
            "precision": true_positive / predicted if predicted else None,
            "recall": true_positive / actual if actual else None,
            "f1": 2 * true_positive / (actual + predicted) if actual + predicted else None,
        })
    return rows


def write_report(data, out, variants):
    """Write report CSVs and return a DataFrame of scores in the supplied model order."""
    reference = data.set_index("row_id", verify_integrity=True).sort_index()
    dates = sorted(reference.Date.unique(), key=lambda day: pd.to_datetime(day, format="%d/%m/%Y"))
    labels = pd.Categorical(reference.CallType, categories=CLASSES).codes
    if len(reference) != 108 or len(dates) != 16 or (labels < 0).any():
        raise ValueError("Q1 exploration expects all 108 Data01 recordings and 16 dates.")
    if ORIGINAL not in variants:
        raise ValueError(f"The {ORIGINAL} baseline is required for paired comparisons.")
    date_codes = pd.Categorical(reference.Date, categories=dates).codes
    date_sizes = np.bincount(date_codes, minlength=len(dates))
    locations = reference.groupby("Date").Location.agg(lambda values: " / ".join(sorted(set(values))))
    arrays = {
        name: _date_arrays(frame, name, reference, labels, date_codes, len(dates))
        for name, frame in variants.items()
    }
    baseline = arrays[ORIGINAL][0].prediction
    weights = np.random.default_rng(SEED).multinomial(
        len(dates), np.full(len(dates), 1 / len(dates)), size=BOOTSTRAP_DRAWS
    )
    point, by_date, confusion, by_class, changes = {}, [], [], [], []
    bootstrap_scores, omitted_scores = {}, {}
    for name, (rows, counts, log_losses) in arrays.items():
        pooled = counts.sum(axis=0)
        probability_model = log_losses is not None
        # NaN marks an unavailable log loss for a hard decision rule.
        daily_losses = log_losses if probability_model else np.full(len(dates), np.nan)
        daily_correct = counts.trace(axis1=1, axis2=2)
        point[name] = {
            "model": name, "n": len(rows), "correct": int(daily_correct.sum()),
            **_scores(pooled, daily_losses.sum()), **_tv_scores(pooled),
            "date_equal_accuracy": (daily_correct / date_sizes).mean(),
            "date_equal_log_loss": (daily_losses / date_sizes).mean(),
            "prediction_type": "probability" if probability_model else "hard_label",
        }
        by_class.extend(_class_rows(name, pooled))
        for label, row in zip(CLASSES, pooled):
            confusion.append({"model": name, "actual_class": label, **dict(zip(CLASSES, row))})
        for index, day in enumerate(dates):
            date_counts = counts[index]
            actual_support = date_counts.sum(axis=1)
            predicted_support = date_counts.sum(axis=0)
            by_date.append({
                "model": name, "Date": day, "locations": locations[day], "n": date_sizes[index],
                "correct": daily_correct[index], "accuracy": daily_correct[index] / date_sizes[index],
                "log_loss": daily_losses[index] / date_sizes[index],
                "flat_actual": actual_support[0], "mod_actual": actual_support[1],
                "flat_predicted": predicted_support[0], "mod_predicted": predicted_support[1],
                "flat_correct": date_counts[0, 0], "mod_correct": date_counts[1, 1],
                **_tv_scores(date_counts),
            })
        different = rows.prediction.ne(baseline)
        for row_id, row in rows.loc[different].iterrows():
            old_correct = baseline.loc[row_id] == row.actual
            correct = row.prediction == row.actual
            changes.append({
                "model": name, "row_id": row_id, "Date": row.Date,
                "Location": reference.loc[row_id, "Location"], "actual": row.actual,
                "baseline_prediction": baseline.loc[row_id], "prediction": row.prediction,
                "change": "corrected" if correct else "new_error" if old_correct else "different_error",
            })
        # Every model shares the actual counts, hence every comparison uses the same draws.
        cubes = np.einsum("rd,dij->rij", weights, counts)
        valid = (cubes.sum(axis=-1) > 0).all(axis=1)
        bootstrap_scores[name] = _scores(cubes[valid], weights[valid] @ daily_losses)
        omitted_scores[name] = _scores(
            pooled - counts,
            daily_losses.sum() - daily_losses,
        )

    pairs = [(name, ORIGINAL) for name in variants if name != ORIGINAL]
    if {"tv-gate-specialist", "hybrid-fixed"}.issubset(variants):
        pairs.append(("tv-gate-specialist", "hybrid-fixed"))
    intervals, omitted = [], []
    for left, right in pairs:
        metrics = CLASS_METRICS
        if arrays[left][2] is not None and arrays[right][2] is not None:
            metrics += ("log_loss",)
        for metric in metrics:
            differences = bootstrap_scores[left][metric] - bootstrap_scores[right][metric]
            low, high = np.quantile(differences, [0.025, 0.975])
            intervals.append({
                "left": left, "right": right, "metric": metric,
                "difference_left_minus_right": point[left][metric] - point[right][metric],
                "q025": low, "q975": high, "valid_date_draws": len(differences),
            })
            for i, day in enumerate(dates):
                left_score, right_score = omitted_scores[left][metric][i], omitted_scores[right][metric][i]
                omitted.append({
                    "left": left, "right": right, "metric": metric, "omitted_date": day,
                    "omitted_calls": date_sizes[i], "left_score": left_score, "right_score": right_score,
                    "difference_left_minus_right": left_score - right_score,
                })

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    scores = pd.DataFrame(point.values())
    change_columns = ("model", "row_id", "Date", "Location", "actual", "baseline_prediction", "prediction", "change")
    for name, table in {
        "scores": scores,
        "confusion": pd.DataFrame(confusion),
        "class_metrics": pd.DataFrame(by_class),
        "by_date": pd.DataFrame(by_date),
        "paired_date_sensitivity": pd.DataFrame(intervals),
        "leave_date_sensitivity": pd.DataFrame(omitted),
        "changes": pd.DataFrame(changes, columns=change_columns),
    }.items():
        table.to_csv(out / f"{name}.csv", index=False)
    return scores
