"""One fixed A=0 adjustment, using only old-model cross-fitted offsets for training."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logsumexp

from .conditional_rebuild import (
    NAMES, P, RESULTS, SCHEMES, approach_masses, check_probabilities, grouped_differences,
    losses, read_by_line, sha,
)
from .joint import Joint, LAMBDAS, STATES, folds, loss


A0 = np.array([0, 2, 4, 6])
ARCHIVE = RESULTS / "conditional_rebuild"
BASE = "acoustic_rebuild"
CANDIDATE = "a0_tilt"
INNER_FOLDS = 3


def apply_tilt(p, natural, shift):
    """Multiply the odds of 110 within A=0; preserve the rest of the joint law."""
    p = np.asarray(p, float)
    natural = np.asarray(natural, dtype=bool)
    if p.ndim != 2 or p.shape[1] != 8 or natural.shape != (len(p),) or not np.isfinite(shift):
        raise ValueError("Expected eight probabilities, a row mask and a finite shift.")
    out = p.copy()
    if shift == 0 or not natural.any():
        return out
    a0 = p[np.ix_(natural, A0)]
    logits = np.log(a0)
    logits[:, -1] += shift
    probabilities = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
    out[np.ix_(natural, A0)] = a0.sum(axis=1, keepdims=True) * probabilities
    return out


def _penalty(d, group):
    """Use the old Bernoulli model's original log-loss penalty selection."""
    y = d.state_main.to_numpy(int)
    candidates = []
    splits = list(folds(d, group, INNER_FOLDS))
    for penalty in LAMBDAS:
        held_out = np.empty((len(d), 8))
        for train, test in splits:
            held_out[test] = Joint("bernoulli", penalty).fit(
                d.iloc[train], y[train]
            ).predict(d.iloc[test])
        candidates.append((loss(y, held_out), penalty))
    return min(candidates)[1]


def _inner_baseline(d, group, scheme, outer):
    offsets = np.empty((len(d), 8))
    evidence = []
    for inner, (train, held) in enumerate(folds(d, group, INNER_FOLDS)):
        inner_training, inner_test = d.iloc[train], d.iloc[held]
        penalty = _penalty(inner_training, group)
        offsets[held] = Joint("bernoulli", penalty).fit(
            inner_training, inner_training.state_main.to_numpy(int)
        ).predict(inner_test)
        for row in inner_test.itertuples():
            evidence.append({
                "validation": scheme, "outer_fold": outer, "inner_fold": inner,
                "csv_line": row.csv_line, "expID": row.expID, "pair_track": row.pair_track,
                "inner_training_rows": len(train), "legacy_lambda": penalty,
            })
    return offsets, evidence


def _fit_offset(d, p):
    take = d.CallType.ne("control").to_numpy() & d.a_flag.eq(0).to_numpy()
    target = d.state_main.to_numpy()[take] == 6
    if len(np.unique(target)) != 2:
        raise ValueError("The calibration fold must include both kinds of natural A=0 outcomes.")
    p110 = p[take, 6]
    other = p[take][:, A0[:-1]].sum(axis=1)
    log_odds = np.log(p110) - np.log(other)

    def score(beta):
        return float(np.sum(expit(log_odds + beta) - target) + beta)

    # The unit ridge bounds the root by the number of calibration rows.
    beta = brentq(score, -len(target), len(target))
    return float(beta), int(len(target)), int(target.sum())


def _read_baseline(d, archived, scheme, group):
    events = d.set_index("csv_line", verify_integrity=True)
    frame = archived.loc[archived.validation.eq(scheme) & archived.method.eq(BASE)]
    frame = frame.set_index("csv_line", verify_integrity=True)
    if set(frame.index) != set(events.index):
        raise ValueError("The archived acoustic reconstruction has different held-out rows.")
    frame = frame.loc[events.index]
    identity = ["expID", "pair_track", "CallType", "Context", "Distance", "Npenguins",
                "VocalNcallsBefore", "state_main", "a_flag"]
    pd.testing.assert_frame_equal(frame[identity], events[identity], check_dtype=False)
    for fold, (_, test) in enumerate(folds(d, group)):
        if not frame.iloc[test].fold.eq(fold).all():
            raise ValueError(f"Archived reconstruction mismatches {scheme} held-out fold {fold}.")
    return frame.reset_index().rename(columns={"state_main": "state"})


def _candidate_oof(baseline, probabilities):
    frame = baseline.copy()
    frame["method"] = CANDIDATE
    frame[P] = probabilities
    frame[["p_heads", "p_vocal", "p_approach"]] = probabilities @ STATES
    frame["p_any"] = probabilities[:, 1:].sum(axis=1)
    return frame


def _losses(p, y):
    result = losses(p, y)
    a0 = (y & 1) == 0
    conditional = p[np.arange(len(y))[a0], y[a0]] / approach_masses(p)[a0, 0]
    result.loc[a0, "a0_composition_nll"] = -np.log(conditional)
    return result


def _check_unchanged(old, new, natural):
    check_probabilities(new)
    np.testing.assert_array_equal(new[~natural], old[~natural])
    np.testing.assert_array_equal(new[:, 1::2], old[:, 1::2])
    np.testing.assert_allclose(approach_masses(new), approach_masses(old), rtol=0, atol=2e-14)
    old_other, new_other = old[:, A0[:-1]], new[:, A0[:-1]]
    np.testing.assert_allclose(new_other / new_other.sum(axis=1, keepdims=True),
                               old_other / old_other.sum(axis=1, keepdims=True),
                               rtol=0, atol=2e-14)
    return float(np.max(np.abs(approach_masses(new) - approach_masses(old))))


def fit_and_score(d, out):
    """Fit via nested grouped predictions and retain the base when validation disagrees."""
    d = d.reset_index(drop="csv_line" in d)
    if (len(d), d.expID.nunique(), d.pair_track.nunique(), d.a_flag.sum(), d.v_any.sum()) != (278, 139, 28, 23, 85):
        raise ValueError("Expected the original paired Q3 Data02 and its formal outcome flags.")
    y = d.state_main.to_numpy(int)
    np.testing.assert_array_equal(y, 4 * d.h + 2 * d.v_any + d.a_flag)
    natural = d.CallType.ne("control").to_numpy()
    natural_a0 = natural & (y % 2 == 0)
    if (int(natural_a0.sum()), int(np.sum(natural_a0 & (y == 6)))) != (116, 28):
        raise ValueError("Expected 116 natural A=0 trials, including 28 observed 110 combinations.")
    archived_path = ARCHIVE / "eight_state_oof.csv"
    manifest = json.loads((ARCHIVE / "run_manifest.json").read_text(encoding="utf-8"))
    if sha(archived_path) != manifest["output_sha256"]["eight_state_oof.csv"]:
        raise ValueError("Held-out reconstruction archive differs from its manifest.")
    archived = pd.read_csv(archived_path)
    old_oof_pair = read_by_line(RESULTS / "joint_oof_pair_bernoulli.csv",
                                d.set_index("csv_line", verify_integrity=True))[P].to_numpy()
    final_shift, final_n, final_events = _fit_offset(d, old_oof_pair)
    coefficients = [{"validation": "full", "outer_fold": -1, "shift": final_shift,
                     "calibration_rows": final_n, "calibration_110": final_events}]
    splits, scores, contrasts, baselines, candidates = [], [], [], [], []
    deltas, errors = {}, {}
    for scheme, group in SCHEMES.items():
        baseline = _read_baseline(d, archived, scheme, group)
        old = baseline[P].to_numpy()
        new = np.empty_like(old)
        for fold, (train, test) in enumerate(folds(d, group)):
            training = d.iloc[train].reset_index(drop=True)
            offsets, fold_rows = _inner_baseline(training, group, scheme, fold)
            splits.extend(fold_rows)
            shift, n, n110 = _fit_offset(training, offsets)
            coefficients.append({"validation": scheme, "outer_fold": fold, "shift": shift,
                                 "calibration_rows": n, "calibration_110": n110})
            new[test] = apply_tilt(old[test], natural[test], shift)
        errors[scheme] = _check_unchanged(old, new, natural)
        old_score, new_score = _losses(old, y), _losses(new, y)
        delta = new_score - old_score
        deltas[scheme] = {"joint_nll_all": float(delta.joint_nll.mean()),
                          "joint_nll_natural": float(delta.loc[natural, "joint_nll"].mean())}
        for scope, take in (("all", np.ones(len(d), bool)), ("natural", natural),
                            ("natural_a0", natural_a0)):
            cols = list(NAMES) + (["a0_composition_nll"] if scope == "natural_a0" else [])
            for name, raw in ((BASE, old_score), (CANDIDATE, new_score)):
                scores.append(dict(validation=scheme, subset=scope, method=name, n_trials=int(take.sum()),
                                   **raw.loc[take, cols].mean().to_dict()))
            contrasts.extend(grouped_differences(delta.loc[take, cols], d[group].to_numpy()[take],
                                                  scheme, scope, CANDIDATE, BASE))
        baseline["p_any"] = old[:, 1:].sum(axis=1)
        baselines.append(baseline)
        candidates.append(_candidate_oof(baseline, new))
    changes = [v for outcome in deltas.values() for v in outcome.values()]
    selected = all(delta <= 0 for delta in changes) and any(delta < 0 for delta in changes)
    summary = {
        "selected_variant": CANDIDATE if selected else BASE,
        "selection_rule": "No positive joint loss point deltas for either all or natural in either held-out scheme.",
        "scope": "Exploratory held-out comparison on the existing 139 pairs and 28 natural tracks.",
        "held_out_point_deltas": deltas,
        "fitted_full_shift": final_shift,
        "selected_shift": final_shift if selected else 0.,
        "natural_a0_n": 116, "natural_a0_110": 28,
        "ridge_penalty": 1.,
        "maximum_a_marginal_errors": errors,
        "a1_and_control_cells_are_identical": True,
    }
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tables = {
        "a0_scores.csv": pd.DataFrame(scores),
        "a0_contrasts.csv": pd.DataFrame(contrasts),
        "a0_nested_folds.csv": pd.DataFrame(splits),
        "a0_coefficients.csv": pd.DataFrame(coefficients),
        "a0_candidate_oof.csv": pd.concat(candidates, ignore_index=True),
    }
    for filename, table in tables.items():
        table.to_csv(out / filename, index=False, float_format="%.17g", lineterminator="\n")
    (out / "a0_selection.json").write_text(json.dumps(summary, indent=2) + "\n",
                                           encoding="utf-8", newline="\n")
    oof = pd.concat(candidates if selected else baselines, ignore_index=True)
    return oof, summary["selected_shift"], summary
