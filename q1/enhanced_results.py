"""Score paired fixed predictions from the Q1 acoustic feature comparison."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import CLASSES


ORIGINAL = "TabICLv2-six"
ENHANCED = "TabICLv2-enhanced"
PRIOR = "train-prior"
PROBABILITY_COLUMNS = [f"p_{label}" for label in CLASSES]
TV_INDEX = CLASSES.index("tv")
SEED = 20261126
BOOTSTRAP_DRAWS = 5000


def _fold_statistics(frame, name, reference, true_labels, date_codes):
    rows = frame.set_index("row_id", verify_integrity=True).sort_index()
    if (
        not rows.index.equals(reference.index)
        or not np.array_equal(rows.Date, reference.Date)
        or not np.array_equal(rows.actual, reference.CallType)
        or not rows.model.eq(name).all()
    ):
        raise ValueError(f"Expected the same Data01 row IDs, dates and labels for {name}.")
    probabilities = rows[PROBABILITY_COLUMNS].to_numpy(dtype=float)
    row_sums = probabilities.sum(axis=1)
    if (
        not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or (probabilities > 1).any()
        or not np.allclose(row_sums, 1, rtol=0, atol=2e-6)
    ):
        raise ValueError(f"Invalid class probabilities for {name}.")
    predictions = probabilities.argmax(axis=1)
    if not np.array_equal(rows.prediction, np.asarray(CLASSES)[predictions]):
        raise ValueError(f"Predicted labels must agree with class probabilities for {name}.")
    date_count = reference.Date.nunique()
    counts = np.zeros((date_count, len(CLASSES), len(CLASSES)), dtype=int)
    np.add.at(counts, (date_codes, true_labels, predictions), 1)
    true_probabilities = probabilities[np.arange(len(rows)), true_labels] / row_sums
    losses = -np.log(np.clip(true_probabilities, np.finfo(float).eps, 1))
    return counts, np.bincount(date_codes, weights=losses, minlength=date_count)


def _scores(counts, loss_sums):
    actual = counts.sum(axis=-1)
    predicted = counts.sum(axis=-2)
    correct = np.diagonal(counts, axis1=-2, axis2=-1)
    total = actual.sum(axis=-1)
    if (actual == 0).any():
        raise ValueError("Three-class scores require at least one observation per class.")
    return {
        "macro_f1": (2 * correct / (actual + predicted)).mean(axis=-1),
        "balanced_accuracy": (correct / actual).mean(axis=-1),
        "accuracy": correct.sum(axis=-1) / total,
        "log_loss": loss_sums / total,
    }


def _tv_scores(counts):
    correct = int(counts[TV_INDEX, TV_INDEX])
    actual = int(counts[TV_INDEX, :].sum())
    predicted = int(counts[:, TV_INDEX].sum())
    return {
        "tv_correct": correct,
        "tv_actual": actual,
        "tv_predicted": predicted,
        "tv_false_positive": predicted - correct,
        "tv_precision": correct / predicted if predicted else None,
        "tv_recall": correct / actual if actual else None,
    }


def write_comparison(data, out, original, enhanced, prior):
    """Write aligned results and apply the conservative feature promotion checks."""
    reference = data.set_index("row_id", verify_integrity=True).sort_index()
    dates = sorted(reference.Date.unique(), key=lambda d: pd.to_datetime(d, format="%d/%m/%Y"))
    if len(reference) != 108 or len(dates) != 16 or set(reference.CallType) != set(CLASSES):
        raise ValueError("The approved Data01 comparison uses 108 calls, 16 dates and three classes.")
    date_codes = pd.Categorical(reference.Date, categories=dates).codes
    labels = pd.Categorical(reference.CallType, categories=CLASSES).codes
    data_by_model = {
        name: _fold_statistics(frame, name, reference, labels, date_codes)
        for name, frame in ((ORIGINAL, original), (ENHANCED, enhanced), (PRIOR, prior))
    }
    date_sizes = np.bincount(date_codes, minlength=len(dates))
    locations = reference.groupby("Date").Location.agg(lambda x: " / ".join(sorted(set(x))))
    point, by_date, class_rows = {}, [], []
    for name, (counts, loss_sums) in data_by_model.items():
        pooled = counts.sum(axis=0)
        daily_correct = counts.trace(axis1=1, axis2=2)
        point[name] = {
            "model": name,
            "n": int(date_sizes.sum()),
            **_scores(pooled, loss_sums.sum()),
            **_tv_scores(pooled),
            "date_equal_accuracy": (daily_correct / date_sizes).mean(),
            "date_equal_log_loss": (loss_sums / date_sizes).mean(),
        }
        for label, row in zip(CLASSES, pooled):
            class_rows.append({"model": name, "actual": label, **dict(zip(CLASSES, row))})
        for idx, date in enumerate(dates):
            by_date.append({
                "model": name, "Date": date, "locations": locations[date], "n": date_sizes[idx],
                "correct": daily_correct[idx], "accuracy": daily_correct[idx] / date_sizes[idx],
                "log_loss": loss_sums[idx] / date_sizes[idx], **_tv_scores(counts[idx]),
            })

    # Date lists are resampled once and shared across all compared variants.
    weights = np.random.default_rng(SEED).multinomial(
        len(dates), np.full(len(dates), 1 / len(dates)), size=BOOTSTRAP_DRAWS
    )
    resampled = {}
    for name, (counts, loss_sums) in data_by_model.items():
        cubes = np.einsum("rd,dij->rij", weights, counts)
        valid = (cubes.sum(axis=-1) > 0).all(axis=1)
        resampled[name] = _scores(cubes[valid], weights[valid] @ loss_sums)
    intervals = []
    for left, right in ((ENHANCED, ORIGINAL), (ORIGINAL, PRIOR), (ENHANCED, PRIOR)):
        for metric in ("macro_f1", "accuracy", "log_loss"):
            delta = resampled[left][metric] - resampled[right][metric]
            lower, upper = np.quantile(delta, [0.025, 0.975])
            intervals.append({
                "left": left, "right": right, "metric": metric,
                "difference_left_minus_right": point[left][metric] - point[right][metric],
                "q025": lower, "q975": upper, "valid_date_draws": len(delta),
            })

    macro_interval = intervals[0]
    original_counts, original_losses = data_by_model[ORIGINAL]
    enhanced_counts, enhanced_losses = data_by_model[ENHANCED]
    original_omissions = _scores(original_counts.sum(axis=0) - original_counts,
                                 original_losses.sum() - original_losses)
    enhanced_omissions = _scores(enhanced_counts.sum(axis=0) - enhanced_counts,
                                 enhanced_losses.sum() - enhanced_losses)
    leave_dates = pd.DataFrame({
        "omitted_date": dates,
        "omitted_calls": date_sizes,
        "original_macro_f1": original_omissions["macro_f1"],
        "enhanced_macro_f1": enhanced_omissions["macro_f1"],
        "difference_enhanced_minus_original": enhanced_omissions["macro_f1"] - original_omissions["macro_f1"],
    })
    minimum_delta = float(leave_dates.difference_enhanced_minus_original.min())
    before_precision, after_precision = point[ORIGINAL]["tv_precision"], point[ENHANCED]["tv_precision"]
    before_recall, after_recall = point[ORIGINAL]["tv_recall"], point[ENHANCED]["tv_recall"]
    checks = {
        "macro_f1_gain": bool(macro_interval["difference_left_minus_right"] > 0),
        "positive_paired_interval": bool(macro_interval["q025"] > 0),
        "positive_after_each_date_omission": minimum_delta > 0,
        "tv_recall_maintained": after_recall >= before_recall,
        "tv_precision_maintained": (
            before_precision is not None and after_precision is not None and after_precision >= before_precision
        ),
    }
    selection = {
        "recommend_enhanced": all(checks.values()),
        "selected_model": ENHANCED if all(checks.values()) else ORIGINAL,
        "checks": checks,
        "macro_f1_gain": float(macro_interval["difference_left_minus_right"]),
        "macro_f1_paired_date_interval": [float(macro_interval["q025"]), float(macro_interval["q975"])],
        "valid_bootstrap_draws": macro_interval["valid_date_draws"],
        "minimum_macro_f1_gain_after_omitting_a_date": minimum_delta,
        "original_tv": _tv_scores(original_counts.sum(axis=0)),
        "enhanced_tv": _tv_scores(enhanced_counts.sum(axis=0)),
        "interval_scope": "Date-composition sensitivity of fixed held-out predictions.",
    }
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(point.values()).to_csv(out / "scores.csv", index=False)
    pd.DataFrame(by_date).to_csv(out / "by_date.csv", index=False)
    pd.DataFrame(class_rows).to_csv(out / "confusion.csv", index=False)
    pd.DataFrame(intervals).to_csv(out / "paired_date_sensitivity.csv", index=False)
    leave_dates.to_csv(out / "leave_date_sensitivity.csv", index=False)
    (out / "selection.json").write_text(json.dumps(selection, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return selection
