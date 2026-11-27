"""Sensitivity of dominant-peak detuning to assumed frequency error bounds.

This is a read-only diagnostic of the 108 supplied acoustic summaries, not a
refitted classifier. The +/-0.5 Hz and +/-1 Hz cases are hypothetical bounds on
each recorded F01 and Fpeak independently. They are not instrument precision
estimates, error distributions, or confidence intervals. No record or label is
altered, and no waveform or missing measurement is reconstructed.

The distance to the nearest integer is triangular: minima may occur at an
integer inside the ratio interval; maxima may occur at a half-integer. Endpoint
evaluation alone is therefore insufficient.
"""

import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from q1.data import CLASSES, load_data


SCENARIOS_HZ = (0.5, 1.0)


def interval_distance_to_integer(lo, hi):
    """Return the exact range of abs(r-round(r)) for r in closed [lo, hi].

    Scalar or broadcast-compatible array arguments are supported. Finite,
    ordered interval endpoints are required; the helper also supports negative
    intervals, although the acoustic ratios passed by run() are positive.
    """
    lower, upper = np.broadcast_arrays(np.asarray(lo, dtype=float), np.asarray(hi, dtype=float))
    if not np.isfinite(lower).all() or not np.isfinite(upper).all():
        raise ValueError("Interval endpoints must be finite.")
    if np.any(lower > upper):
        raise ValueError("Interval lower endpoint exceeds upper endpoint.")
    left = np.abs(lower - np.rint(lower))
    right = np.abs(upper - np.rint(upper))
    contains_integer = np.ceil(lower) <= np.floor(upper)
    contains_half_integer = np.ceil(lower - 0.5) <= np.floor(upper - 0.5)
    minimum = np.where(contains_integer, 0.0, np.minimum(left, right))
    maximum = np.where(contains_half_integer, 0.5, np.maximum(left, right))
    if minimum.ndim == 0:
        return float(minimum), float(maximum)
    return minimum, maximum


def _native(value):
    if isinstance(value, dict):
        return {str(k): _native(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, np.ndarray)):
        return [_native(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def _json(path, value):
    path.write_text(json.dumps(_native(value), ensure_ascii=False, indent=2,
                               allow_nan=False) + "\n", encoding="utf-8")


def self_check():
    """Check interval extrema against corner cases and a dense independent grid."""
    cases = [
        (.99, 1.01, 0., .01),
        (1.49, 1.51, .49, .5),
        (1.2, 1.2, .2, .2),
        (1., 1., 0., 0.),
        (1.5, 1.5, .5, .5),
        (1.1, 1.4, .1, .4),
        (1.6, 1.9, .1, .4),
        (.9, 1.6, 0., .5),
        (-1.1, -.9, 0., .1),
        (-1.6, -1.4, .4, .5),
        (-2., 3., 0., .5),
    ]
    for lo, hi, expected_min, expected_max in cases:
        np.testing.assert_allclose(interval_distance_to_integer(lo, hi),
                                   [expected_min, expected_max], atol=1e-12, rtol=0)
    rng = np.random.default_rng(20261127)
    for _ in range(100):
        lo = rng.uniform(-3., 5.)
        hi = lo + rng.uniform(0., 2.)
        bound_lo, bound_hi = interval_distance_to_integer(lo, hi)
        grid = np.linspace(lo, hi, 10001)
        grid_h = abs(grid - np.rint(grid))
        assert grid_h.min() >= bound_lo - 1e-12
        assert grid_h.max() <= bound_hi + 1e-12
        # A triangular wave is 1-Lipschitz; grid extrema are at most one step
        # from the exact extrema, independently checking both returned bounds.
        step = (hi - lo) / 10000
        assert grid_h.min() <= bound_lo + step + 1e-12
        assert grid_h.max() >= bound_hi - step - 1e-12
        wider_lo, wider_hi = interval_distance_to_integer(lo - .05, hi + .05)
        assert wider_lo <= bound_lo + 1e-12 and wider_hi >= bound_hi - 1e-12
    for bad in ((2., 1.), (np.nan, 1.), (0., np.inf)):
        try:
            interval_distance_to_integer(*bad)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid interval was accepted.")
    return {"passed": True, "exact_corner_cases": len(cases),
            "dense_grid_cases": 100, "grid_points_per_case": 10001,
            "invalid_cases_rejected": 3}


def _pairwise_by_date(intervals):
    rows = []
    for error_hz, scenario in intervals.groupby("error_bound_hz", sort=True):
        for first, second in combinations(CLASSES, 2):
            for date, day in scenario.groupby("date", sort=True):
                a, b = day[day.call == first], day[day.call == second]
                if a.empty or b.empty:
                    continue
                nominal_a = a.h_nominal.to_numpy()[:, None]
                nominal_b = b.h_nominal.to_numpy()[None, :]
                # Strict separation is guaranteed only when the whole first
                # interval lies strictly below/above the whole second interval.
                lower = a.h_upper.to_numpy()[:, None] < b.h_lower.to_numpy()[None, :]
                higher = a.h_lower.to_numpy()[:, None] > b.h_upper.to_numpy()[None, :]
                unresolved = ~(lower | higher)
                total = len(a) * len(b)
                rows.append(dict(
                    error_bound_hz=error_hz, first=first, second=second, date=date,
                    n_first=len(a), n_second=len(b), pairs=total,
                    nominal_first_lower=int((nominal_a < nominal_b).sum()),
                    nominal_first_higher=int((nominal_a > nominal_b).sum()),
                    nominal_tied=int((nominal_a == nominal_b).sum()),
                    guaranteed_first_lower=int(lower.sum()),
                    guaranteed_first_higher=int(higher.sum()),
                    unresolved=int(unresolved.sum()),
                    guaranteed_first_lower_fraction=lower.sum()/total,
                    guaranteed_first_higher_fraction=higher.sum()/total,
                    unresolved_fraction=unresolved.sum()/total,
                ))
    return pd.DataFrame(rows)


def _pairwise_summary(by_date):
    rows = []
    for (error_hz, first, second), group in by_date.groupby(
            ["error_bound_hz", "first", "second"], sort=True):
        total = int(group.pairs.sum())
        item = dict(error_bound_hz=error_hz, first=first, second=second,
                    comparable_dates=len(group), pairs=total)
        for name in ("nominal_first_lower", "nominal_first_higher", "nominal_tied",
                     "guaranteed_first_lower", "guaranteed_first_higher", "unresolved"):
            item[name] = int(group[name].sum())
            item[name + "_pair_weighted_fraction"] = group[name].sum()/total
            item[name + "_date_equal_fraction"] = (group[name]/group.pairs).mean()
        item["interpretation"] = "Descriptive within-date cross-class pairs, not independent replicates"
        rows.append(item)
    return pd.DataFrame(rows)


def run(data, out):
    """Propagate frozen frequency bounds; save only new diagnostic outputs."""
    checks = self_check()
    required = ["row_id", "Date", "CallType", "F01", "Fpeak"]
    source = data[required].copy().sort_values("row_id").reset_index(drop=True)
    if len(source) != 108 or source.row_id.nunique() != 108:
        raise ValueError("Expected all 108 unique source rows.")
    if source.CallType.value_counts().to_dict() != {"flat": 44, "mod": 40, "tv": 24}:
        raise ValueError("Unexpected call-type distribution.")
    frequencies = source[["F01", "Fpeak"]].to_numpy(float)
    if not np.isfinite(frequencies).all() or not (frequencies > max(SCENARIOS_HZ)).all():
        raise ValueError("Frequency bounds must remain finite and strictly positive.")
    source["date"] = pd.to_datetime(source.Date, format="%d/%m/%Y", errors="raise").dt.strftime("%Y-%m-%d")
    ratio = source.Fpeak.to_numpy(float) / source.F01.to_numpy(float)
    nominal = abs(ratio - np.rint(ratio))
    all_rows = []
    for error_hz in SCENARIOS_HZ:
        part = source[["row_id", "date", "CallType", "F01", "Fpeak"]].rename(columns={"CallType": "call"})
        part["error_bound_hz"] = error_hz
        part["f01_lower"] = part.F01 - error_hz
        part["f01_upper"] = part.F01 + error_hz
        part["fpeak_lower"] = part.Fpeak - error_hz
        part["fpeak_upper"] = part.Fpeak + error_hz
        part["ratio_nominal"] = ratio
        part["ratio_lower"] = part.fpeak_lower / part.f01_upper
        part["ratio_upper"] = part.fpeak_upper / part.f01_lower
        part["h_nominal"] = nominal
        part["h_lower"], part["h_upper"] = interval_distance_to_integer(part.ratio_lower, part.ratio_upper)
        part["h_interval_width"] = part.h_upper - part.h_lower
        part["includes_integer_ratio"] = part.h_lower == 0
        assert (part.h_nominal >= part.h_lower - 1e-12).all()
        assert (part.h_nominal <= part.h_upper + 1e-12).all()
        all_rows.append(part)
    intervals = pd.concat(all_rows, ignore_index=True)
    summary_rows = []
    for (error_hz, call), group in intervals.groupby(["error_bound_hz", "call"], sort=True):
        summary_rows.append(dict(
            error_bound_hz=error_hz, call=call, n=len(group), dates=group.date.nunique(),
            h_nominal_median=group.h_nominal.median(),
            h_median_lower_bound=group.h_lower.median(),
            h_median_upper_bound=group.h_upper.median(),
            h_nominal_q25=group.h_nominal.quantile(.25),
            h_nominal_q75=group.h_nominal.quantile(.75),
            records_allowing_h_zero=int(group.includes_integer_ratio.sum()),
            median_h_interval_width=group.h_interval_width.median(),
        ))
    class_summary = pd.DataFrame(summary_rows)
    by_date = _pairwise_by_date(intervals)
    pairwise = _pairwise_summary(by_date)
    # Wider uncertainty may destroy a guaranteed order, but cannot create one.
    half = intervals[intervals.error_bound_hz == .5].set_index("row_id")
    one = intervals[intervals.error_bound_hz == 1.].set_index("row_id")
    assert (one.h_lower <= half.h_lower + 1e-12).all()
    assert (one.h_upper >= half.h_upper - 1e-12).all()
    for key, narrow in pairwise[pairwise.error_bound_hz == .5].set_index(["first", "second"]).iterrows():
        wide = pairwise[(pairwise.error_bound_hz == 1.) & (pairwise["first"] == key[0]) &
                        (pairwise["second"] == key[1])].iloc[0]
        assert wide.guaranteed_first_lower <= narrow.guaranteed_first_lower
        assert wide.guaranteed_first_higher <= narrow.guaranteed_first_higher
        assert wide.unresolved >= narrow.unresolved
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for filename, frame in (("row_intervals.csv", intervals), ("class_medians.csv", class_summary),
                            ("same_date_pairs.csv", by_date), ("pairwise_summary.csv", pairwise)):
        frame.to_csv(out/filename, index=False, float_format="%.12g")
    result = {
        "scenario_error_bounds_hz": list(SCENARIOS_HZ),
        "source_rows": len(source), "source_dates": source.date.nunique(),
        "selected_input_sha256": hashlib.sha256(source[required].to_csv(index=False).encode("utf-8")).hexdigest(),
        "source_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "source_columns": required,
        "model_refit": False, "records_removed": 0, "labels_changed": 0,
        "scenario_meaning": "Independent bounded perturbations of the two recorded frequencies; not measured instrument errors or confidence intervals.",
        "class_median_intervals": class_summary.to_dict("records"),
        "same_date_ordering": pairwise.to_dict("records"),
        "interpretation_limits": [
            "The lower/upper medians bound possible class medians under the assumed boxes; they are not sampling intervals.",
            "Guaranteed order means the order holds throughout both record-specific boxes, not an estimated probability.",
            "Pair fractions are shown both pooled and equal-date because within-date pairs reuse recordings.",
            "No distribution of error, model of microphone precision or systematic shared bias was estimated.",
            "This check concerns the dominant peak relative to F01, not a complete measure of harmonic purity.",
        ],
        "checks": checks,
    }
    _json(out/"summary.json", result)
    _json(out/"verification.json", dict(checks, all_nominal_values_contained=True,
                                      widening_bounds_preserves_nesting=True,
                                      no_guaranteed_order_created_by_widening=True,
                                      all_108_rows_per_scenario=True))
    return _native(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results/q1/acoustic_explanation/resolution"))
    args = parser.parse_args()
    result = run(load_data(args.data), args.out)
    print(json.dumps({"source_rows": result["source_rows"],
                      "class_median_intervals": result["class_median_intervals"],
                      "same_date_ordering": result["same_date_ordering"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
