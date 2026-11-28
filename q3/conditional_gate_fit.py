"""One fixed context contrast for any visible behavior in natural A=0 trials."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit

from .conditional_followup_fit import (
    A0, INNER_FOLDS, _fit_offset, _inner_baseline, _penalty, apply_tilt,
)
from .conditional_rebuild import (
    NAMES, P, RESULTS, SCHEMES, approach_masses, check_probabilities,
    grouped_differences, losses, sha,
)
from .joint import Joint, STATES, folds


BASE = "a0_tilt"
CANDIDATE = "context_gate"
FOLLOWUP = RESULTS / "conditional_followup"
NONEMPTY = A0[1:]


def apply_gate(p, natural, searching, beta, center):
    """Redistribute within A=0 without changing the nonempty composition."""
    p = np.asarray(p, dtype=float)
    natural = np.asarray(natural, dtype=bool)
    searching = np.asarray(searching, dtype=bool)
    if (p.ndim != 2 or p.shape[1] != 8 or natural.shape != (len(p),)
            or searching.shape != (len(p),) or not np.isfinite([beta, center]).all()
            or not 0 <= center <= 1):
        raise ValueError("Expected eight-state predictions, valid masks and finite gate parameters.")
    out = p.copy()
    if beta == 0 or not natural.any():
        return out
    active = p[np.ix_(natural, NONEMPTY)]
    active_mass = active.sum(axis=1)
    empty_mass = p[natural, 0]
    total = active_mass + empty_mass
    log_odds = np.log(active_mass) - np.log(empty_mass)
    eta = log_odds + beta * (searching[natural].astype(float) - center)
    out[natural, 0] = total * expit(-eta)
    out[np.ix_(natural, NONEMPTY)] = (total * expit(eta) / active_mass)[:, None] * active
    return out


def _fit_gate(d, p):
    take = d.CallType.ne("control").to_numpy() & d.a_flag.eq(0).to_numpy()
    searching = d.Context.eq("searching").to_numpy()[take].astype(float)
    target = d.state_main.to_numpy()[take] != 0
    if np.unique(searching).size != 2 or np.unique(target).size != 2:
        raise ValueError("Gate calibration requires both contexts and both outcomes.")
    center = searching.mean()
    x = searching - center
    log_odds = np.log(p[take][:, NONEMPTY].sum(axis=1)) - np.log(p[take, 0])

    def gradient(beta):
        return float(np.dot(x, expit(log_odds + beta*x) - target) + beta)

    # Unit ridge makes the derivative strictly increasing, and this bracket
    # dominates the magnitude of any gradient from the binary likelihood.
    bound = np.abs(x).sum() + 1.
    return float(brentq(gradient, -bound, bound)), float(center), int(take.sum())


def _inner_followup(d, group, scheme, outer):
    """Get honest inner predictions of the preceding 110-adjusted conditional."""
    p = np.empty((len(d), 8))
    evidence = []
    for inner, (tr, te) in enumerate(folds(d, group, INNER_FOLDS)):
        train, held = d.iloc[tr].reset_index(drop=True), d.iloc[te]
        a0_training_offsets, _ = _inner_baseline(train, group, scheme, outer)
        offset, a0_n, a0_110 = _fit_offset(train, a0_training_offsets)
        penalty = _penalty(train, group)
        old = Joint("bernoulli", penalty).fit(train, train.state_main.to_numpy(int)).predict(held)
        p[te] = apply_tilt(old, held.CallType.ne("control").to_numpy(), offset)
        evidence.extend(
            dict(validation=scheme, outer_fold=outer, inner_fold=inner,
                 csv_line=row.csv_line, expID=row.expID, pair_track=row.pair_track,
                 inner_training_rows=len(tr), inner_a0_rows=a0_n, inner_a0_110=a0_110,
                 legacy_lambda=penalty, inner_110_shift=offset)
            for row in held.itertuples()
        )
    return p, evidence


def _oof_base(d):
    path = FOLLOWUP / "joint_oof.csv"
    manifest = json.loads((FOLLOWUP / "run_manifest.json").read_text(encoding="utf-8"))
    if (manifest["fitting"]["selected_variant"] != BASE
            or sha(path) != manifest["output_sha256"]["joint_oof.csv"]):
        raise ValueError("Expected the unchanged selected follow-up OOF archive.")
    archived = pd.read_csv(path)
    if len(archived) != 2*len(d) or set(archived.validation) != set(SCHEMES):
        raise ValueError("Expected both OOF schemes in the preceding model archive.")
    for scheme, group in SCHEMES.items():
        base = (archived.loc[archived.validation.eq(scheme)]
                .set_index("csv_line", verify_integrity=True))
        if set(base.index) != set(d.csv_line) or not base.method.eq(BASE).all():
            raise ValueError("Previous model OOF identity mismatch.")
        base = base.loc[d.csv_line].reset_index()
        identity = ["csv_line", "expID", "pair_track", "CallType", "Context", "Distance",
                    "Npenguins", "VocalNcallsBefore", "h", "v_any", "a_flag"]
        pd.testing.assert_frame_equal(base[identity], d[identity], check_dtype=False)
        np.testing.assert_array_equal(base.state, d.state_main)
        for fold, (_, test) in enumerate(folds(d, group)):
            if not base.iloc[test].fold.eq(fold).all():
                raise ValueError(f"Wrong archived {scheme} fold assignment.")
        check_probabilities(base[P].to_numpy(float))
        yield scheme, group, base


def _gate_probability(p):
    return p[:, NONEMPTY].sum(axis=1) / approach_masses(p)[:, 0]


def _losses(p, state):
    result = losses(p, state)
    a0 = state % 2 == 0
    active = state[a0] != 0
    gate = _gate_probability(p[a0])
    result.loc[a0, "gate_nll"] = -np.log(np.where(active, gate, 1.-gate))
    return result


def _check(old, new, natural, state, delta):
    check_probabilities(new)
    np.testing.assert_array_equal(new[~natural], old[~natural])
    np.testing.assert_array_equal(new[:, 1::2], old[:, 1::2])
    difference = np.abs(approach_masses(new) - approach_masses(old))
    np.testing.assert_allclose(difference, 0., atol=2e-14, rtol=0)
    a, b = old[:, NONEMPTY], new[:, NONEMPTY]
    np.testing.assert_allclose(a / a.sum(axis=1, keepdims=True),
                               b / b.sum(axis=1, keepdims=True), atol=2e-14, rtol=0)
    np.testing.assert_allclose(delta.joint_nll, delta.gate_nll.fillna(0.), atol=4e-15, rtol=0)
    assert (state % 2 == 0).sum() == delta.gate_nll.notna().sum()
    return float(difference.max())


def fit_and_score(d, out):
    """Compare the fixed candidate and return the selected OOF predictions."""
    d = d.reset_index(drop="csv_line" in d)
    if (len(d), d.expID.nunique(), d.pair_track.nunique(), d.a_flag.sum(), d.v_any.sum()) != (278, 139, 28, 23, 85):
        raise ValueError("Expected the original paired Q3 Data02 and its formal outcome flags.")
    state = d.state_main.to_numpy(int)
    np.testing.assert_array_equal(state, 4*d.h + 2*d.v_any + d.a_flag)
    natural = d.CallType.ne("control").to_numpy()
    searching = d.Context.eq("searching").to_numpy()
    natural_a0 = natural & (state % 2 == 0)
    searching_a0 = natural_a0 & searching
    other_a0 = natural_a0 & ~searching
    actual = state != 0
    if (natural_a0.sum(), searching_a0.sum(), (searching_a0 & actual).sum()) != (116, 28, 26):
        raise ValueError("Expected the original natural A=0 counts and 26 nonempty searching rows.")

    coefficients, splits, scores, contrasts, contexts = [], [], [], [], []
    baselines, candidates = [], []
    decisions, errors = {}, {}
    full_beta = full_center = None
    for scheme, group, baseline in _oof_base(d):
        old = baseline[P].to_numpy(float)
        if scheme == "pair":
            full_beta, full_center, n = _fit_gate(d, old)
            coefficients.append(dict(validation="full", outer_fold=-1, beta=full_beta,
                                     searching_center=full_center, calibration_rows=n))
        new = np.empty_like(old)
        for fold, (tr, te) in enumerate(folds(d, group)):
            train = d.iloc[tr].reset_index(drop=True)
            p, evidence = _inner_followup(train, group, scheme, fold)
            beta, center, n = _fit_gate(train, p)
            splits.extend(evidence)
            coefficients.append(dict(validation=scheme, outer_fold=fold, beta=beta,
                                     searching_center=center, calibration_rows=n))
            new[te] = apply_gate(old[te], natural[te], searching[te], beta, center)
        old_score, new_score = _losses(old, state), _losses(new, state)
        delta = new_score - old_score
        errors[scheme] = _check(old, new, natural, state, delta)
        old_b, new_b = _gate_probability(old), _gate_probability(new)
        n_actual = int(actual[searching_a0].sum())
        decisions[scheme] = {
            "searching_error_base": float(abs(old_b[searching_a0].sum() - n_actual)),
            "searching_error_candidate": float(abs(new_b[searching_a0].sum() - n_actual)),
            "joint_nll_all_delta": float(delta.joint_nll.mean()),
            "joint_nll_natural_delta": float(delta.loc[natural, "joint_nll"].mean()),
            "other_context_gate_nll_delta": float(delta.loc[other_a0, "gate_nll"].mean()),
        }
        scopes = (
            ("all", np.ones(len(d), bool)), ("natural", natural), ("natural_a0", natural_a0),
            ("searching_a0", searching_a0), ("other_a0", other_a0),
        )
        for scope, take in scopes:
            cols = list(NAMES) + (["gate_nll"] if scope.endswith("a0") else [])
            for method, values in ((BASE, old_score), (CANDIDATE, new_score)):
                scores.append(dict(validation=scheme, subset=scope, method=method, n_trials=int(take.sum()),
                                   **values.loc[take, cols].mean().to_dict()))
            contrasts.extend(grouped_differences(delta.loc[take, cols], d[group].to_numpy()[take],
                                                  scheme, scope, CANDIDATE, BASE))
        for context in ("commuting", "searching", "after"):
            take = natural_a0 & d.Context.eq(context).to_numpy()
            contexts.append(dict(validation=scheme, context=context, n_trials=int(take.sum()),
                                 actual_any=int(actual[take].sum()), expected_any_base=float(old_b[take].sum()),
                                 expected_any_candidate=float(new_b[take].sum()),
                                 gate_nll_base=float(old_score.loc[take, "gate_nll"].mean()),
                                 gate_nll_candidate=float(new_score.loc[take, "gate_nll"].mean())))
        candidate = baseline.assign(method=CANDIDATE)
        candidate[P] = new
        candidate[["p_heads", "p_vocal", "p_approach"]] = new @ STATES
        candidate["p_any"] = new[:, 1:].sum(axis=1)
        baselines.append(baseline)
        candidates.append(candidate)

    accepted = all(
        r["searching_error_candidate"] < r["searching_error_base"]
        and r["joint_nll_all_delta"] < 0 and r["joint_nll_natural_delta"] < 0
        and r["other_context_gate_nll_delta"] <= 0 for r in decisions.values()
    )
    summary = dict(accepted=accepted, selected_variant=CANDIDATE if accepted else BASE,
                   beta=full_beta, searching_center=full_center,
                   selected_beta=full_beta if accepted else 0.,
                   selection_rule="Both schemes: searching count error decreases, all and natural joint NLL decrease, other-context gate NLL does not increase.",
                   criteria_by_scheme=decisions, max_approach_marginal_errors=errors,
                   ridge_penalty=1., scope="Exploratory held-out comparison on the original paired experiments.")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    candidate_oof = pd.concat(candidates, ignore_index=True)
    tables = {
        "gate_scores.csv": pd.DataFrame(scores),
        "gate_contrasts.csv": pd.DataFrame(contrasts),
        "gate_context_counts.csv": pd.DataFrame(contexts),
        "gate_coefficients.csv": pd.DataFrame(coefficients),
        "gate_nested_folds.csv": pd.DataFrame(splits),
        "gate_candidate_oof.csv": candidate_oof,
    }
    for filename, table in tables.items():
        table.to_csv(out / filename, index=False, float_format="%.17g", lineterminator="\n")
    (out / "gate_selection.json").write_text(json.dumps(summary, indent=2) + "\n",
                                             encoding="utf-8", newline="\n")
    return candidate_oof if accepted else pd.concat(baselines, ignore_index=True), summary
