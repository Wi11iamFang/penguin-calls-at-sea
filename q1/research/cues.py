"""Bounded acoustic-cue and ideal-beat diagnostics for the supplied Data01.

The two primary group tests concern dominant harmonic position and detuning.
The beat relation is an exploratory, within-two-voice consistency check. It is
not a three-class validation, a label correction, or a missing-value imputer.
No observation is removed because it fits a proposed mechanism poorly.

The ratio/detuning definitions follow the existing fivecheck representation
(Zeta-li/penguin-calls-at-sea, bcf258a9). The ideal identity is the two-tone beat
relation, https://openstax.org/books/university-physics-volume-1/pages/17-6-beats;
its applicability to these animal measurements is the hypothesis being checked.
"""

from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kruskal, rankdata

from ..data import CLASSES, FEATURES


SEED = 20261127
PERMUTATIONS = 3999
PRIMARY_FEATURES = ("ratio", "detuning")
BEAT_METRICS = (
    "pearson", "spearman", "mean_error_hz", "mae_hz", "median_abs_error_hz",
    "rmse_hz", "median_ratio",
)


def _native(value):
    """Write strict JSON: undefined numerical summaries become null, not NaN."""
    if isinstance(value, dict):
        return {str(k): _native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_native(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _json(path, value):
    path.write_text(json.dumps(_native(value), ensure_ascii=False, indent=2,
                               allow_nan=False) + "\n", encoding="utf-8")


def _csv(path, frame):
    frame.to_csv(path, index=False, float_format="%.12g")


def make_cues(data):
    """Pointwise transformations; no labels or other rows enter the features.

    relative_median is log(Q50/F01); quartile_position locates Q50 within the
    middle spectral band. log_bandwidth means log(Q75/Q25), not an absolute
    difference. The 1 Hz denominator guard matches the existing feature code.
    """
    required = ["row_id", "Date", "CallType", *FEATURES, "F02", "PulseRate"]
    missing = sorted(set(required) - set(data.columns))
    if missing:
        raise ValueError(f"Missing Data01 columns: {missing}")
    if data.row_id.duplicated().any():
        raise ValueError("row_id must uniquely identify the original record")
    raw = data[list(FEATURES)].to_numpy(dtype=float)
    if not np.isfinite(raw).all() or np.any(raw <= 0):
        raise ValueError("Common measurements must be finite and positive")
    if not np.isin(data.CallType, CLASSES).all():
        raise ValueError("Unexpected call type")
    if not ((data.Q25 <= data.Q50) & (data.Q50 <= data.Q75)).all():
        raise ValueError("Spectral quartiles are out of order")
    for name in ("F02", "PulseRate"):
        observed = data[name].dropna().to_numpy(float)
        if not np.isfinite(observed).all() or np.any(observed <= 0):
            raise ValueError(f"Observed {name} must be finite and positive")

    result = data[["row_id", "CallType", *FEATURES, "F02", "PulseRate"]].copy()
    result = result.rename(columns={"CallType": "call"})
    result.insert(1, "date", pd.to_datetime(data.Date, format="%d/%m/%Y",
                                          errors="raise").dt.strftime("%Y-%m-%d"))
    result["log_f0"] = np.log(result.F01)
    result["ratio"] = result.Fpeak / result.F01
    result["nearest_harmonic"] = np.rint(result.ratio).astype(int)
    result["detuning"] = abs(result.ratio - result.nearest_harmonic)
    result["log_bandwidth"] = np.log(result.Q75 / result.Q25)
    result["relative_median"] = np.log(result.Q50 / result.F01)
    width = np.maximum(result.Q75 - result.Q25, 1.0)
    result["quartile_position"] = (result.Q50 - result.Q25) / width
    result["delta_f"] = abs(result.F02 - result.F01)
    result["beat_error"] = result.PulseRate - result.delta_f
    result["beat_ratio"] = result.PulseRate / result.delta_f.where(result.delta_f > 0)
    return result.sort_values("row_id").reset_index(drop=True)


def feature_descriptions(cues):
    features = (*FEATURES, "F02", "PulseRate", "ratio", "detuning", "delta_f")
    records = []
    for call in CLASSES:
        part = cues[cues.call == call]
        for feature in features:
            observed = part[feature].dropna()
            q25, median, q75 = (observed.quantile([.25, .5, .75]).to_numpy()
                               if len(observed) else [np.nan] * 3)
            records.append(dict(call=call, feature=feature, n_total=len(part),
                                n_observed=len(observed), n_missing=part[feature].isna().sum(),
                                median=median, q25=q25, q75=q75,
                                min=observed.min(), max=observed.max()))
    return pd.DataFrame(records)


def harmonic_orders(cues):
    records = []
    for call in CLASSES:
        part = cues[cues.call == call]
        for order in sorted(cues.nearest_harmonic.unique()):
            count = int((part.nearest_harmonic == order).sum())
            records.append(dict(call=call, order=int(order), count=count,
                                fraction=count / len(part)))
    return pd.DataFrame(records)


def holm_adjust(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1., np.maximum.accumulate(
        p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def conditional_rank_tests(cues):
    """Two Kruskal statistics, permuting labels only within their own dates.

    Fixed per-date class counts preserve the sampling composition. This needs
    within-date exchangeability under the null; date blocking does not recover
    unavailable bird identities. Holm correction covers exactly these two tests.
    """
    values = cues[list(PRIMARY_FEATURES)].to_numpy()
    codes = pd.Categorical(cues.call, categories=CLASSES).codes
    blocks = [np.flatnonzero(cues.date.to_numpy() == day)
              for day in sorted(cues.date.unique())]
    ranks = rankdata(values, axis=0)
    n = len(cues)
    counts = np.bincount(codes, minlength=len(CLASSES))
    if (counts == 0).any():
        raise ValueError("All three classes are required for the group tests")
    tie_correction = np.array([
        1 - np.sum(c ** 3 - c) / (n ** 3 - n)
        for c in [np.unique(values[:, j], return_counts=True)[1]
                  for j in range(len(PRIMARY_FEATURES))]
    ])
    if (tie_correction <= 0).any():
        raise ValueError("Cannot test a constant feature")

    def statistic(labels):
        sums = np.stack([ranks[labels == k].sum(axis=0) for k in range(len(CLASSES))])
        centered = sums - counts[:, None] * (n + 1) / 2
        return 12 * np.sum(centered ** 2 / counts[:, None], axis=0) / (
            n * (n + 1) * tie_correction)

    observed = statistic(codes)
    direct = [kruskal(*(values[codes == k, j] for k in range(len(CLASSES)))).statistic
              for j in range(len(PRIMARY_FEATURES))]
    np.testing.assert_allclose(observed, direct, atol=1e-10)
    rng = np.random.default_rng(SEED)
    exceed = np.ones(len(PRIMARY_FEATURES), dtype=int)
    for _ in range(PERMUTATIONS):
        permuted = codes.copy()
        for block in blocks:
            permuted[block] = rng.permutation(codes[block])
        exceed += statistic(permuted) >= observed - 1e-10
    p_values = exceed / (PERMUTATIONS + 1)
    mixed_dates = sum(len(np.unique(codes[b])) > 1 for b in blocks)
    return pd.DataFrame(dict(
        feature=PRIMARY_FEATURES, H=observed, p_within_date=p_values,
        p_holm_two=holm_adjust(p_values), permutations=PERMUTATIONS,
        recordings=n, dates=len(blocks), mixed_label_dates=mixed_dates,
        assumption="within-date label exchangeability; no bird identity available",
    ))


def within_date_effects(cues, bootstrap_draws):
    """Date-equally weighted pairwise Cliff effects, descriptive rather than tests."""
    rng = np.random.default_rng(SEED + 1)
    detail, summaries = [], []
    for feature in PRIMARY_FEATURES:
        for first, second in combinations(CLASSES, 2):
            matched = []
            for day, block in cues.groupby("date", sort=True):
                a = block.loc[block.call == first, feature].to_numpy()
                b = block.loc[block.call == second, feature].to_numpy()
                if len(a) == 0 or len(b) == 0:
                    continue
                effect = np.sign(a[:, None] - b[None, :]).mean()
                matched.append(effect)
                detail.append(dict(feature=feature, first=first, second=second, date=day,
                                   n_first=len(a), n_second=len(b), cliffs_delta=effect))
            effects = np.asarray(matched)
            if len(effects):
                draws = rng.choice(effects, size=(bootstrap_draws, len(effects)), replace=True).mean(axis=1)
                lo, hi = np.quantile(draws, [.025, .975])
            else:
                lo = hi = np.nan
            summaries.append(dict(feature=feature, first=first, second=second,
                                  comparable_dates=len(effects),
                                  mean_date_cliffs_delta=effects.mean() if len(effects) else np.nan,
                                  lower=lo, upper=hi, positive_dates=int((effects > 0).sum()),
                                  negative_dates=int((effects < 0).sum()),
                                  bootstrap_draws=bootstrap_draws,
                                  scope="descriptive equal-date effect; interval not multiplicity-adjusted"))
    return pd.DataFrame(detail), pd.DataFrame(summaries)


def correlation(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def _beat_metrics_arrays(x, y):
    """Numerical summaries; ranks must be recomputed for each resample."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    error = y - x
    ratios = np.divide(y, x, out=np.full(len(x), np.nan), where=x > 0)
    return dict(pearson=correlation(x, y), spearman=correlation(rankdata(x), rankdata(y)),
                mean_error_hz=error.mean() if len(error) else np.nan,
                mae_hz=np.abs(error).mean() if len(error) else np.nan,
                median_abs_error_hz=np.median(abs(error)) if len(error) else np.nan,
                rmse_hz=np.sqrt(np.mean(error ** 2)) if len(error) else np.nan,
                median_ratio=np.nanmedian(ratios) if np.isfinite(ratios).any() else np.nan)


def beat_metrics(frame):
    return dict(n=len(frame), dates=frame.date.nunique(),
                **_beat_metrics_arrays(frame.delta_f.to_numpy(float),
                                       frame.PulseRate.to_numpy(float)))


def beat_diagnostics(cues, out, bootstrap_draws):
    """Inspect all tv records, preserving missing PR and all large residuals."""
    pairs = cues.loc[cues.call.eq("tv"), [
        "row_id", "date", "call", "F01", "F02", "delta_f", "PulseRate", "beat_error", "beat_ratio"
    ]].copy()
    complete = pairs.dropna(subset=["F01", "F02", "PulseRate", "delta_f"])
    _csv(out / "beat_pairs.csv", pairs)
    point = beat_metrics(complete)
    rng = np.random.default_rng(SEED + 2)
    dates = sorted(complete.date.unique())
    # Preserve the original draw-major RNG order and concatenated row order,
    # but select NumPy rows instead of constructing 2,000 temporary DataFrames.
    date_values = complete.date.to_numpy()
    blocks = [np.flatnonzero(date_values == date) for date in dates]
    all_x = complete.delta_f.to_numpy(float)
    all_y = complete.PulseRate.to_numpy(float)
    samples = {key: [] for key in BEAT_METRICS}
    for _ in range(bootstrap_draws):
        chosen = rng.integers(len(blocks), size=len(blocks))
        rows = np.concatenate([blocks[i] for i in chosen])
        metrics = _beat_metrics_arrays(all_x[rows], all_y[rows])
        for key in BEAT_METRICS:
            if np.isfinite(metrics[key]):
                samples[key].append(metrics[key])
    intervals = {}
    for key, values in samples.items():
        lo, hi = np.quantile(values, [.025, .975]) if values else (np.nan, np.nan)
        intervals[key] = dict(lower=lo, upper=hi, valid_draws=len(values))

    leave = []
    within = []
    prediction = []
    for date in dates:
        training = complete[complete.date != date]
        held = complete[complete.date == date]
        assert not set(training.row_id) & set(held.row_id)
        leave.append(dict(omitted_date=date, **beat_metrics(training)))
        within.append(dict(date=date, **beat_metrics(held)))
        train_mean = training.PulseRate.mean()
        for row in held.itertuples():
            prediction.append(dict(row_id=row.row_id, date=date, observed=row.PulseRate,
                                   ideal_beat_prediction=row.delta_f,
                                   training_date_mean_prediction=train_mean,
                                   n_train=len(training), training_dates=training.date.nunique()))
    _csv(out / "beat_leave_one_date.csv", pd.DataFrame(leave))
    _csv(out / "beat_within_date.csv", pd.DataFrame(within))
    prediction = pd.DataFrame(prediction).sort_values("row_id")
    _csv(out / "beat_oof.csv", prediction)
    errors = {}
    for name in ("ideal_beat_prediction", "training_date_mean_prediction"):
        e = prediction[name] - prediction.observed
        date_mse = (prediction.assign(squared_error=e ** 2).groupby("date").squared_error.mean())
        errors[name] = dict(n=len(e), mae_hz=abs(e).mean(), rmse_hz=np.sqrt(np.mean(e ** 2)),
                            date_equal_rmse_hz=np.sqrt(date_mse.mean()))
    summary = dict(
        task="A_within_tv_mechanism", all_tv=len(pairs), missing_pulse_rate=int(pairs.PulseRate.isna().sum()),
        point_estimates=point, date_cluster_intervals=intervals, bootstrap_draws=bootstrap_draws,
        prediction_comparison=errors,
        hypothesis="For ideal two-tone beating, pulse rate equals abs(F02-F01). No scale or integer multiple was fitted.",
        interval_scope="Exploratory complete-record, date-cluster sensitivity; not a confidence claim about novel recordings.",
        limitations=[
            "20 complete observations in the supplied input; missing PR records remain unfilled.",
            "F01/F02 are average-spectrum measurements while PR comes from temporal amplitude analysis.",
            "Within-tv association cannot demonstrate three-class discrimination or causal sound production.",
            "Descriptive within-date correlations with fewer than three records or no variance are undefined.",
            "The training-mean comparator is refit without the held date; the ideal beat rule has no fitted parameter.",
        ],
        no_record_removal=True, no_relabeling=True, no_imputation=True,
    )
    _json(out / "beat_summary.json", summary)
    return summary


def run(data, out, bootstrap_draws=2000):
    """Save deterministic cue evidence and return a compact JSON-safe summary."""
    if not isinstance(bootstrap_draws, int) or bootstrap_draws < 1:
        raise ValueError("bootstrap_draws must be a positive integer")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cues = make_cues(data)
    _csv(out / "cues.csv", cues)
    _csv(out / "feature_summary.csv", feature_descriptions(cues))
    _csv(out / "harmonic_orders.csv", harmonic_orders(cues))
    tests = conditional_rank_tests(cues)
    _csv(out / "cue_tests.csv", tests)
    detail, summary = within_date_effects(cues, bootstrap_draws)
    _csv(out / "within_date_pairwise_by_day.csv", detail)
    _csv(out / "within_date_pairwise.csv", summary)
    beat = beat_diagnostics(cues, out, bootstrap_draws)
    result = dict(recordings=len(cues), dates=cues.date.nunique(),
                  primary_test_family=list(PRIMARY_FEATURES),
                  primary_tests=tests.to_dict("records"),
                  beat_complete=beat["point_estimates"]["n"],
                  beat_dates=beat["point_estimates"]["dates"],
                  beat_point_estimates=beat["point_estimates"],
                  beat_prediction_comparison=beat["prediction_comparison"],
                  missing_value_policy="Describe observed values; no cross-class imputation or deleted input rows.",
                  no_classifier_performance_claim=True)
    _json(out / "cue_summary.json", result)
    return _native(result)
