"""A bounded within-two-voice check of dominant-peak alignment to two harmonic grids.

The second grid necessarily cannot increase the nearest-grid distance. This
module tests whether the *correctly paired* F02 provides more improvement than
F02 values permuted only among two-voice calls recorded on the same date.
No classifier, imputation, outlier removal, or fitted frequency multiplier is
used. Hz is the common distance unit for both grids.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from q1.data import SOURCE_SHA256, load_data


SEED = 20261127
N_PERMUTATIONS = 3999


def grid_distances(peak, first, second):
    """Distance to the nearest integer multiple, measured in the same Hz unit."""
    k1 = np.rint(peak / first)
    k2 = np.rint(peak / second)
    d1 = np.abs(peak - k1 * first)
    d2 = np.abs(peak - k2 * second)
    union = np.minimum(d1, d2)
    return k1, k2, d1, d2, union


def permutation_statistics(peak, first, second, blocks, draws=N_PERMUTATIONS, seed=SEED):
    """Batch arithmetic, preserving every draw and within-date RNG call.

    Member checks are applied to the full permutation matrix, not removed.
    The immutable first-grid distance is evaluated just once.
    """
    _, _, d1, _, _ = grid_distances(peak, first, second)
    rng = np.random.default_rng(seed)
    permuted = np.empty((draws, len(second)), dtype=float)
    for row in permuted:
        for block in blocks:
            row[block] = rng.permutation(second[block])
    for block in blocks:
        np.testing.assert_array_equal(
            np.sort(permuted[:, block], axis=1),
            np.tile(np.sort(second[block]), (draws, 1)))
    d2 = np.abs(peak[None, :] - np.rint(peak[None, :] / permuted) * permuted)
    gain = d1[None, :] - np.minimum(d1[None, :], d2)
    return pd.DataFrame({
        "permutation": np.arange(1, draws + 1),
        "mean_improvement_hz": gain.mean(axis=1),
        "median_improvement_hz": np.median(gain, axis=1),
        "second_grid_closer_count": (d2 < d1[None, :]).sum(axis=1),
    })


def run(data, out):
    """Write the fixed 24-record, 3,999-draw diagnostic and return its summary."""
    tv = data.loc[data.CallType.eq("tv"), ["row_id", "Date", "F01", "F02", "Fpeak"]].copy()
    tv = tv.sort_values("row_id").reset_index(drop=True)
    if len(tv) != 24 or tv.row_id.nunique() != 24:
        raise ValueError("This frozen diagnostic requires all 24 unique two-voice calls.")
    numbers = tv[["F01", "F02", "Fpeak"]].to_numpy(float)
    if not np.isfinite(numbers).all() or not (numbers > 0).all():
        raise ValueError("Frequency measurements must be observed, finite and positive.")
    tv["date"] = pd.to_datetime(tv.Date, format="%d/%m/%Y").dt.strftime("%Y-%m-%d")
    first, second, peak = numbers.T
    k1, k2, d1, d2, union = grid_distances(peak, first, second)
    gain = d1 - union
    observed = float(gain.mean())
    pairs = pd.DataFrame({
        "row_id": tv.row_id, "date": tv.date, "F01": first, "F02": second,
        "Fpeak": peak, "nearest_order_F01": k1.astype(int), "nearest_order_F02": k2.astype(int),
        "distance_F01_hz": d1, "distance_F02_hz": d2, "distance_union_hz": union,
        "improvement_hz": gain, "second_grid_closer": d2 < d1,
        "distance_F01_over_F01": d1 / first, "distance_F02_over_F01": d2 / first,
        "distance_union_over_F01": union / first,
    })
    dates = sorted(tv.date.unique())
    blocks = [np.flatnonzero(tv.date.to_numpy() == date) for date in dates]
    null = permutation_statistics(peak, first, second, blocks)
    exceeds = int((null.mean_improvement_hz.to_numpy() >= observed - 1e-12).sum())
    p_value = (1 + exceeds) / (1 + N_PERMUTATIONS)
    summary = {
        "task": "A_within_tv_dual_harmonic_grid",
        "n": len(tv), "dates": len(dates),
        "source_row_ids": tv.row_id.astype(int).tolist(),
        "expected_source_sha256": SOURCE_SHA256,
        "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "seed": SEED, "permutations": N_PERMUTATIONS,
        "primary_statistic": "mean(d1 - min(d1,d2)), in Hz",
        "observed_mean_improvement_hz": observed,
        "observed_median_improvement_hz": float(np.median(gain)),
        "second_grid_closer_count": int((d2 < d1).sum()),
        "equal_distance_count": int((d2 == d1).sum()),
        "mean_distance_F01_hz": float(d1.mean()),
        "mean_distance_F02_hz": float(d2.mean()),
        "mean_distance_union_hz": float(union.mean()),
        "median_distance_F01_hz": float(np.median(d1)),
        "median_distance_union_hz": float(np.median(union)),
        "null_mean_improvement_hz": float(null.mean_improvement_hz.mean()),
        "null_reference_quantiles_hz": dict(zip(
            ["q025", "q50", "q975"],
            [float(x) for x in np.quantile(null.mean_improvement_hz, [.025, .5, .975])])),
        "null_at_least_observed_count": exceeds,
        "one_sided_conditional_permutation_p": p_value,
        "p_formula": "(1 + number of shuffled statistics >= observed) / 4000",
        "null_hypothesis": "F02 pairing is exchangeable among tv calls within a recording date, conditional on the observed F01 and Fpeak values.",
        "interpretation_scope": "Whether actual within-date pairing yields more peak alignment than an additional day-matched but mismatched grid.",
        "limitations": [
            "The union distance decreases by construction; raw decrease alone is not evidence.",
            "The conditional null requires within-date exchangeability; individual/source dependence is not identified.",
            "Manual F01/F02 measurement and peak extraction can induce coupling; this check does not separate it from biology.",
            "This is exploratory within-tv evidence, not a three-class accuracy result or proof of sound-production causality.",
            "The test does not evaluate missing F02 values, and no missing values or labels were changed.",
        ],
        "no_classifier_change": True, "no_imputation": True, "all_tv_records_retained": True,
    }
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(out / "paired_distances.csv", index=False, float_format="%.12g")
    null.to_csv(out / "permutations.csv", index=False, float_format="%.12g")
    pd.DataFrame({"date": dates, "tv_records": [len(b) for b in blocks]}).to_csv(
        out / "date_blocks.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results/q1/acoustic_explanation/dual_grid"))
    args = parser.parse_args()
    summary = run(load_data(args.data), args.out)
    print(json.dumps({k: summary[k] for k in ["n", "dates", "observed_mean_improvement_hz",
        "observed_median_improvement_hz", "second_grid_closer_count", "null_mean_improvement_hz",
        "one_sided_conditional_permutation_p"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
