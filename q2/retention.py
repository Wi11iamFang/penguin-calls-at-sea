"""Descriptive threshold retention of anonymous correlation comparisons.

Shares concern comparison positions sharing recordings, not independent source
samples or animal recognition. Missing-value bounds assume a defined latent
correlation at every missing position; otherwise they are stress scenarios.
No cross-file row pairing or sampling confidence interval is constructed.
"""
import numpy as np
import pandas as pd
from .uncertainty import CALLS, METRICS, DISTANCES, _validate

INTERPRETATION = "comparison_position_share_not_independent_source_or_animal_probability"


def _threshold(value):
    tau = np.asarray(value, dtype=float)
    if tau.ndim != 0 or not np.isfinite(tau) or not -1 <= tau <= 1:
        raise ValueError("Threshold must be one finite correlation in [-1,1]")
    return float(tau)


def passing_summary(values, threshold):
    """Count passing values, retaining the observed and planned denominators."""
    tau = _threshold(threshold)
    raw = np.asarray(values, dtype=float)
    if raw.shape != (300,) or np.isinf(raw).any():
        raise ValueError("Expected 300 finite-or-missing comparison positions")
    observed = np.sort(raw[np.isfinite(raw)])
    if not len(observed) or (np.abs(observed) > 1).any():
        raise ValueError("Expected observed correlations in [-1,1]")
    n = len(observed)
    h = int((observed >= tau).sum())
    mean = float(observed.mean())
    return dict(observed_mean=mean, mean_pass=bool(mean >= tau),
        valid_comparisons=n, missing_comparisons=300-n,
        passing_comparisons=h, observed_passing_share=h/n,
        planned_300_passing_lower=h/300,
        planned_300_passing_upper=(h+300-n)/300,
        interpretation=INTERPRETATION)


def retention_summary(raw, thresholds=(.5, .6, .7)):
    """One row per call, representation, measured distance and threshold.

    Raw axes are (3 calls, 3 representations, 300 comparison positions,
    7 distances). The mean and shares use exactly the same observed positions.
    """
    array = _validate(raw)
    try:
        taus = tuple(_threshold(t) for t in thresholds)
    except TypeError as exc:
        raise ValueError("Thresholds must be a nonempty sequence") from exc
    if not taus or len(set(taus)) != len(taus):
        raise ValueError("Thresholds must be nonempty and unique")
    rows = []
    for k, call in enumerate(CALLS):
        for j, metric in enumerate(METRICS):
            for h, distance in enumerate(DISTANCES):
                for tau in taus:
                    rows.append(dict(call=call, metric=metric,
                        distance_m=float(distance), threshold=tau,
                        **passing_summary(array[k,j,:,h], tau)))
    return pd.DataFrame(rows)
