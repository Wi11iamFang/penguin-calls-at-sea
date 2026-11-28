"""Frozen acoustic-rule and behavioural-boundary scenarios; no model fitting.

Scenario differences are decision sensitivity, not confidence intervals or
calibrated perception. Anonymous propagation comparisons are never attached to
individual Data02 playback rows.
"""
import argparse
from dataclasses import dataclass
import itertools
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import brentq
from scipy.special import logsumexp

from q3.joint import FEATURES, PAIRS, STATES, design
from .functional import (
    CALLS, CONTEXTS, FrozenM7, METRICS, RHOS, WEIGHTS,
    cue_score, read_inputs, sha,
)

ROOT = Path(__file__).resolve().parents[2]
RULES = tuple(f"{kind}_{weight}" for kind in RHOS for weight in WEIGHTS) + ("hard_min",)
TAUS = (.5, .6, .7)
QS = (.1, .25, .5)
GOALS = {"contact": 1, "recruitment": 2}  # H, V, A state columns.
DISTANCES = (4., 8., 16., 32., 50., 64., 100., 128., 150., 256.)
VALUE_TOL = 2e-12
DISTANCE_TOL = 1e-7


def rule_spec(candidate):
    if candidate not in RULES:
        raise ValueError(f"Unknown fixed candidate: {candidate}")
    if candidate == "hard_min":
        return "min", WEIGHTS["equal"]
    kind, weight = candidate.rsplit("_", 1)
    return RHOS[kind], WEIGHTS[weight]


def score(parts, candidate):
    """Reuse the previous positive-cue implementation without retraining."""
    rho, weights = rule_spec(candidate)
    a = np.asarray(parts, float)
    return cue_score(a.reshape(-1, 3), rho, weights).reshape(a.shape[:-1])


def envelope_requirement(spectrogram, spectrum, tau, candidate):
    """Minimum E in [0,1]; zero denotes a mathematical continuous limit."""
    fixed = np.asarray([spectrogram, spectrum], float)
    if not np.isfinite(fixed).all() or (fixed <= 0).any() or (fixed > 1).any():
        raise ValueError("Fixed spectral cues must lie in (0,1]")
    if not np.isfinite(tau) or not 0 <= tau <= 1:
        raise ValueError("The correlation threshold must lie in [0,1]")
    rho, weights = rule_spec(candidate)
    at_zero = float(np.dot(fixed, weights[:2])) if rho == 1. else 0.

    def value(e):
        return at_zero if e == 0 else float(score([*fixed, e], candidate))

    at_one = value(1.)
    if at_zero >= tau - VALUE_TOL:
        required, status = 0., "zero_sufficient"
    elif at_one < tau - VALUE_TOL:
        required, status = np.nan, "unreachable"
    elif rho == "min":
        # If a fixed cue equals tau, the passing plateau starts at E=tau.
        required, status = float(tau), "reachable"
    elif abs(at_one - tau) <= VALUE_TOL:
        required, status = 1., "reachable"
    else:
        required = brentq(lambda e: value(e) - tau, 0., 1., xtol=1e-13)
        status = "reachable"
    return dict(required_envelope=required, status=status,
                score_at_zero=at_zero, score_at_one=at_one)


def _unique(values, tol=1e-10):
    result = []
    for value in sorted(float(v) for v in values):
        if not result or value - result[-1] > tol:
            result.append(value)
    return result


def exponential_roots(coefficients, exponents, lower, upper):
    """All zeros of a finite real exponential polynomial on a finite interval.

    Factoring out its lowest exponential leaves a constant term. Its derivative
    has one fewer term, so recursively locating derivative zeros partitions the
    interval into monotone pieces. This also retains tangencies and narrow dips
    which a fixed distance grid could miss. Values are scaled only for numerical
    evaluation; the positive scaling does not change any signs or roots.
    """
    c, s = np.asarray(coefficients, float), np.asarray(exponents, float)
    if c.shape != s.shape or c.ndim != 1 or not np.isfinite(c).all() or not np.isfinite(s).all():
        raise ValueError("Finite coefficient/exponent vectors of the same length required")
    if not np.isfinite([lower, upper]).all() or lower > upper:
        raise ValueError("Invalid root support")
    grouped = {}
    for a, b in zip(c, s):
        grouped[float(b)] = grouped.get(float(b), 0.) + float(a)
    terms = sorted((b, a) for b, a in grouped.items() if a != 0.)
    if len(terms) <= 1:
        return []
    s, c = np.array(terms).T
    c /= abs(c).max()
    s -= s[0]

    def value(x):
        logs = np.log(abs(c)) + s*x
        return float(np.dot(np.sign(c), np.exp(logs-logs.max())))

    critical = exponential_roots(c[1:]*s[1:], s[1:], lower, upper)
    nodes = _unique([lower, *critical, upper])
    result = [x for x in nodes if abs(value(x)) <= VALUE_TOL]
    for a, b in zip(nodes[:-1], nodes[1:]):
        fa, fb = value(a), value(b)
        if fa*fb < 0 and abs(fa) > VALUE_TOL and abs(fb) > VALUE_TOL:
            result.append(brentq(value, a, b, xtol=1e-13))
    return _unique(result)


class FrozenQ3:
    """Evaluate only the saved additive, pairwise Bernoulli model."""
    def __init__(self, path):
        self.path = Path(path)
        self.record = json.loads(self.path.read_text(encoding="utf-8"))
        r = self.record
        if (r.get("family") != "bernoulli" or r.get("features") != FEATURES
                or r.get("states") != "HVA, 000..111"):
            raise ValueError("Unexpected frozen Q3 architecture or feature order")
        self.theta = np.asarray(r["theta"], float)
        if self.theta.shape != (3*len(FEATURES)+3,) or not np.isfinite(self.theta).all():
            raise ValueError("Invalid frozen Q3 coefficients")
        self.beta = self.theta[:-3].reshape(len(FEATURES), 3)

    def predict(self, frame):
        if (not set(frame.CallType).issubset({"control", *CALLS})
                or not set(frame.Context).issubset(CONTEXTS)):
            raise ValueError("Unknown frozen-Q3 stimulus or context")
        numeric = frame[["Distance", "Npenguins", "VocalNcallsBefore"]].to_numpy(float)
        if (not np.isfinite(numeric).all() or (numeric[:, :2] <= 0).any()
                or (numeric[:, 2] < 0).any()):
            raise ValueError("Invalid frozen-Q3 covariates")
        logits = design(frame) @ self.beta @ STATES.T + PAIRS @ self.theta[-3:]
        return np.exp(logits-logsumexp(logits, axis=1)[:, None])

    def probability(self, call, context, distance, goal):
        distances = np.atleast_1d(distance).astype(float)
        frame = pd.DataFrame(dict(CallType=call, Context=context, Distance=distances,
                                  Npenguins=8., VocalNcallsBefore=0.))
        answer = self.predict(frame) @ STATES[:, GOALS[goal]]
        return float(answer[0]) if np.ndim(distance) == 0 else answer

    def threshold_roots(self, call, context, goal, q, lower, upper):
        frame = pd.DataFrame([dict(CallType=call, Context=context, Distance=50.,
                                   Npenguins=8., VocalNcallsBefore=0.)])
        intercepts = (design(frame) @ self.beta @ STATES.T + PAIRS @ self.theta[-3:])[0]
        slopes = self.beta[FEATURES.index("log_distance_50")] @ STATES.T
        c = (STATES[:, GOALS[goal]]-q) * np.exp(intercepts-intercepts.max())
        roots = exponential_roots(c, slopes, np.log(lower/50.), np.log(upper/50.))
        return [float(50.*np.exp(x)) for x in roots]


def replay_export(model, exported):
    predictions = model.predict(exported)
    columns = [f"p_{i:03b}" for i in range(8)]
    expected = exported[columns].to_numpy(float)
    errors = [float(np.max(abs(predictions-expected)))]
    for name, col in (("heads", 0), ("vocal", 1), ("approach", 2)):
        errors.append(float(np.max(abs(predictions @ STATES[:, col]-exported[f"p_{name}"]))))
    errors.append(float(np.max(abs(1.-predictions[:, 0]-exported.p_any))))
    maximum = max(errors)
    if maximum > 2e-12:
        raise ValueError(f"Frozen Q3 does not reproduce exported probabilities: {maximum}")
    return dict(rows=len(exported), state_and_marginal_columns=12,
                maximum_absolute_error=maximum, tolerance=2e-12, passed=True)


def _merge_intervals(intervals):
    result = []
    for a, b in sorted(intervals):
        if result and a <= result[-1][1] + DISTANCE_TOL:
            result[-1][1] = max(b, result[-1][1])
        else:
            result.append([float(a), float(b)])
    return result


@dataclass
class PassRange:
    status: str
    radius_m: float
    intervals: list

    @property
    def later_intervals(self):
        return self.intervals if self.status == "below_near" else self.intervals[1:]


def continuous_range(function, threshold, lower, upper, roots=()):
    """Closed pass sets and the first near-connected component, including ties."""
    if lower > upper:
        raise ValueError("Reversed range support")
    nodes = _unique([lower, *[r for r in roots if lower <= r <= upper], upper], tol=1e-8)
    passed = lambda d: float(function(d)) >= threshold - VALUE_TOL
    intervals = [[d, d] for d in nodes if passed(d)]
    for a, b in zip(nodes[:-1], nodes[1:]):
        if passed((a+b)/2.):
            intervals.append([a, b])
    intervals = _merge_intervals(intervals)
    if not passed(lower):
        return PassRange("below_near", np.nan, intervals)
    if not intervals or abs(intervals[0][0]-lower) > DISTANCE_TOL:
        raise ValueError("Missing near passing component")
    radius = intervals[0][1]
    return PassRange("right_censored" if abs(radius-upper) <= DISTANCE_TOL else "crossing",
                     float(radius), intervals)


def intersect_ranges(acoustic, behavior, lower, upper):
    intersections = []
    for a, b in acoustic.intervals:
        for c, d in behavior.intervals:
            start, end = max(a, c), min(b, d)
            if start <= end + DISTANCE_TOL:
                intersections.append([start, max(start, end)])
    intersections = _merge_intervals(intersections)
    a_fail, b_fail = acoustic.status == "below_near", behavior.status == "below_near"
    if a_fail or b_fail:
        limiter = "both_below_near" if a_fail and b_fail else (
            "acoustic_below_near" if a_fail else "behavior_below_near")
        return PassRange("below_near", np.nan, intersections), limiter
    end = min(acoustic.radius_m, behavior.radius_m)
    if acoustic.status == behavior.status == "right_censored":
        status, limiter = "right_censored", "support_boundary"
    elif abs(acoustic.radius_m-behavior.radius_m) <= DISTANCE_TOL:
        status, limiter = "crossing", "both"
    else:
        status = "crossing"
        limiter = "acoustic" if acoustic.radius_m < behavior.radius_m else "behavior"
    return PassRange(status, end, intersections), limiter


def support_table(behavior):
    rows = []
    for call, context in itertools.product(CALLS, CONTEXTS):
        d = behavior[(behavior.CallType == call) & (behavior.Context == context)]
        if d.empty:
            raise ValueError(f"Empty Q3 support stratum {call}/{context}")
        lower, upper = max(4., float(d.Distance.min())), min(256., float(d.Distance.max()))
        group_ok = bool(d.Npenguins.min() <= 8 <= d.Npenguins.max())
        rows.append(dict(CallType=call, Context=context, stratum_n=len(d),
            observed_distance_min_m=float(d.Distance.min()), observed_distance_max_m=float(d.Distance.max()),
            support_min_m=lower, support_max_m=upper,
            group_min=float(d.Npenguins.min()), group_max=float(d.Npenguins.max()),
            group_supported=group_ok, baseline_min=float(d.VocalNcallsBefore.min()),
            baseline_max=float(d.VocalNcallsBefore.max()),
            baseline_supported=bool(d.VocalNcallsBefore.min() <= 0 <= d.VocalNcallsBefore.max()),
            exact_group_baseline_n=int(((d.Npenguins == 8) & (d.VocalNcallsBefore == 0)).sum()),
            joint_covariate_support_guaranteed=False,
            support_status="supported_marginal_bounds" if group_ok and lower <= upper else (
                "group_unsupported" if not group_ok else "distance_unsupported")))
    return pd.DataFrame(rows)


def _range_fields(prefix, result):
    return {f"{prefix}_status": result.status, f"{prefix}_radius_m": result.radius_m,
            f"{prefix}_pass_intervals": json.dumps(result.intervals, separators=(",", ":")),
            f"{prefix}_later_intervals": json.dumps(result.later_intervals, separators=(",", ":"))}


def decision_ranges(frozen, model, supports):
    rows = []
    for support in supports.to_dict("records"):
        call, context = support["CallType"], support["Context"]
        lower, upper = support["support_min_m"], support["support_max_m"]
        if support["support_status"] != "supported_marginal_bounds":
            for goal, tau, q, candidate in itertools.product(GOALS, TAUS, QS, RULES):
                empty = PassRange("unsupported", np.nan, [])
                rows.append(dict(**support, goal=goal, candidate=candidate, tau=tau, q=q,
                    Npenguins=8, VocalNcallsBefore=0, limiter=support["support_status"],
                    **{key: value for prefix in ("acoustic", "behavior", "joint")
                       for key, value in _range_fields(prefix, empty).items()}))
            continue

        def parts(distances):
            return frozen.evaluate(pd.DataFrame(dict(CallType=call, Distance=np.atleast_1d(distances))))

        acoustic = {}
        for candidate, tau in itertools.product(RULES, TAUS):
            fun = lambda d, c=candidate: float(score(parts(d)[0], c))
            a, b = fun(lower)-tau, fun(upper)-tau
            roots = [brentq(lambda d: fun(d)-tau, lower, upper, xtol=1e-10)] if a*b < 0 else []
            if a == 0.: roots.append(lower)
            if b == 0.: roots.append(upper)
            acoustic[candidate, tau] = continuous_range(fun, tau, lower, upper, roots)
        for goal, q in itertools.product(GOALS, QS):
            fun = lambda d: model.probability(call, context, d, goal)
            roots = model.threshold_roots(call, context, goal, q, lower, upper)
            behavior = continuous_range(fun, q, lower, upper, roots)
            for candidate, tau in itertools.product(RULES, TAUS):
                a = acoustic[candidate, tau]
                joint, limiter = intersect_ranges(a, behavior, lower, upper)
                rows.append(dict(**support, goal=goal, candidate=candidate, tau=tau, q=q,
                    Npenguins=8, VocalNcallsBefore=0, limiter=limiter,
                    **_range_fields("acoustic", a), **_range_fields("behavior", behavior),
                    **_range_fields("joint", joint)))
    return pd.DataFrame(rows)


def summarize_rules(ranges):
    rows = []
    for keys, d in ranges.groupby(["CallType", "Context", "goal", "tau", "q"], sort=True):
        statuses = set(d.joint_status)
        finite = d.joint_status.eq("crossing").all()
        radius = d.joint_radius_m.dropna()
        same_radius = bool(len(radius) == len(RULES) and radius.max()-radius.min() <= DISTANCE_TOL)
        if statuses == {"unsupported"}:
            conclusion = "unsupported_stratum"
        elif statuses == {"below_near"}:
            conclusion = "all_rules_below_near"
        elif statuses == {"right_censored"}:
            conclusion = "all_rules_pass_through_support"
        elif finite and same_radius:
            conclusion = "rule_invariant_finite_boundary"
        elif finite:
            conclusion = "rule_dependent_finite_boundary"
        else:
            conclusion = "rule_dependent_boundary_status"
        behavior_limited = bool(same_radius and set(d.limiter).issubset({"behavior", "both"}))
        rows.append(dict(zip(["CallType", "Context", "goal", "tau", "q"], keys),
            n_rules=len(d), conclusion=conclusion, all_finite_crossings=bool(finite),
            minimum_conditional_radius_m=float(radius.min()) if len(radius) == len(RULES) else np.nan,
            maximum_conditional_radius_m=float(radius.max()) if len(radius) == len(RULES) else np.nan,
            conditional_span_m=float(radius.max()-radius.min()) if len(radius) == len(RULES) else np.nan,
            common_behavior_limit=behavior_limited, stop_acoustic_optimization=behavior_limited,
            states="|".join(sorted(statuses)), limiters="|".join(sorted(set(d.limiter)))))
    return pd.DataFrame(rows)


def rank_calls(ranges):
    """Strict orders require finite crossings within every call's common window."""
    rows = []
    for keys, d in ranges.groupby(["Context", "goal", "tau", "q"], sort=True):
        common_lower, common_upper = float(d.support_min_m.max()), float(d.support_max_m.min())
        orders, valid = {}, True
        for candidate, g in d.groupby("candidate", sort=False):
            comparable = (len(g) == 3 and g.joint_status.eq("crossing").all()
                and common_lower <= common_upper
                and g.joint_radius_m.between(common_lower-DISTANCE_TOL, common_upper+DISTANCE_TOL).all())
            ordered = g.sort_values("joint_radius_m", ascending=False)
            if not comparable or np.any(abs(np.diff(ordered.joint_radius_m)) <= DISTANCE_TOL):
                valid = False
                orders[candidate] = "undetermined"
            else:
                orders[candidate] = ">".join(ordered.CallType)
        conclusion = ("strict_rule_invariant_order" if valid and len(set(orders.values())) == 1 else
                      "rule_dependent_order" if valid else "undetermined_boundary_or_support")
        rows.append(dict(zip(["Context", "goal", "tau", "q"], keys), conclusion=conclusion,
            common_support_min_m=common_lower, common_support_max_m=common_upper,
            stratum_supports_differ=bool(d.support_min_m.nunique() > 1 or d.support_max_m.nunique() > 1),
            order=next(iter(orders.values())) if conclusion == "strict_rule_invariant_order" else "undetermined",
            orders_by_rule=json.dumps(orders, sort_keys=True)))
    return pd.DataFrame(rows)


def compare_functions(ranges):
    rows = []
    for keys, d in ranges.groupby(["CallType", "Context", "tau", "q"], sort=True):
        orders = {}
        for candidate, g in d.groupby("candidate", sort=False):
            g = g.set_index("goal")
            if not g.joint_status.eq("crossing").all():
                orders[candidate] = "undetermined"
                continue
            delta = g.loc["contact", "joint_radius_m"] - g.loc["recruitment", "joint_radius_m"]
            orders[candidate] = "equal" if abs(delta) <= DISTANCE_TOL else (
                "contact_longer" if delta > 0 else "recruitment_longer")
        values = set(orders.values())
        stable = len(values) == 1 and "undetermined" not in values
        rows.append(dict(zip(["CallType", "Context", "tau", "q"], keys),
            conclusion=next(iter(values)) if stable else "undetermined_or_rule_dependent",
            finite_rule_invariant=stable, orders_by_rule=json.dumps(orders, sort_keys=True)))
    return pd.DataFrame(rows)


def envelope_table(frozen):
    rows = []
    for call, distance in itertools.product(CALLS, DISTANCES):
        parts = frozen.evaluate(pd.DataFrame([dict(CallType=call, Distance=distance)]))[0]
        for candidate, tau in itertools.product(RULES, TAUS):
            current = float(score(parts, candidate))
            rows.append(dict(CallType=call, Distance=distance, candidate=candidate, tau=tau,
                **dict(zip(METRICS, parts)), current_score=current, current_pass=bool(current >= tau-VALUE_TOL),
                **envelope_requirement(*parts[:2], tau, candidate)))
    return pd.DataFrame(rows)


def run(behavior_path, curves_path, q3_model_path, q3_export_path, out):
    paths = {"behavior_inputs": Path(behavior_path), "behavior_source": Path(behavior_path).with_name("source.json"),
             "frozen_m7": Path(curves_path), "frozen_q3": Path(q3_model_path), "q3_export": Path(q3_export_path)}
    before = {name: sha(path) for name, path in paths.items()}
    frame = read_inputs(behavior_path)
    frozen, model = FrozenM7(curves_path), FrozenQ3(q3_model_path)
    exported = pd.read_csv(q3_export_path)
    replay = replay_export(model, exported)
    supports = support_table(frame)
    # The snapshots must also agree about which observed strata support Q3.
    for r in supports.to_dict("records"):
        e = exported[(exported.CallType == r["CallType"]) & (exported.Context == r["Context"])]
        if e.empty:
            raise ValueError("Q3 export lacks a natural stimulus stratum")
        for col, key in (("stratum_n", "stratum_n"), ("distance_min", "observed_distance_min_m"),
                         ("distance_max", "observed_distance_max_m"), ("group_min", "group_min"),
                         ("group_max", "group_max")):
            if not np.allclose(e[col].to_numpy(float), r[key], atol=1e-12, rtol=0):
                raise ValueError(f"Q2/Q3 support mismatch: {r['CallType']}/{r['Context']}/{col}")
    ranges = decision_ranges(frozen, model, supports)
    tables = dict(support=supports, decision_ranges=ranges, rule_summary=summarize_rules(ranges),
                  call_rankings=rank_calls(ranges), functional_order=compare_functions(ranges),
                  envelope_requirements=envelope_table(frozen))
    after = {name: sha(path) for name, path in paths.items()}
    if before != after:
        raise RuntimeError("A frozen input changed during the decision audit")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out/f"{name}.csv", index=False, encoding="utf-8", float_format="%.12g", lineterminator="\n")
    protocol = Path(__file__).with_name("STRUCTURE_DECISION_PROTOCOL.md")
    code_paths = [Path(__file__), Path(__file__).with_name("functional.py"),
                  ROOT/"q2/fusion_models.py", ROOT/"q2/models.py", ROOT/"q3/joint.py"]
    manifest = dict(version="q2-frozen-structure-decision-v1", input_hashes=before,
        input_paths={k: p.resolve().as_posix() for k, p in paths.items()}, frozen_inputs_unchanged=True,
        code_hashes={p.relative_to(ROOT).as_posix(): sha(p) for p in code_paths},
        protocol_sha256=sha(protocol), q3_export_replay=replay,
        scenarios=dict(candidates=list(RULES), tau=list(TAUS), q=list(QS),
                       Npenguins=8, VocalNcallsBefore=0, envelope_distances_m=list(DISTANCES)),
        numerical=dict(value_tolerance=VALUE_TOL, distance_tolerance_m=DISTANCE_TOL,
            behavior_roots="Recursive critical-point isolation of the exact frozen exponential polynomial",
            acoustic_roots="Bracketed roots of fixed monotone M7 generalized means"),
        support="Per-call/context observed distance intersection with 4–256 m; N=8 inside marginal group bounds; joint covariate support not guaranteed",
        interpretation="Operating scenarios, not confidence intervals, auditory calibration, trained sensory weights, or predictive gains; no propagation comparison shares assigned to Data02 rows",
        rows={name: len(table) for name, table in tables.items()},
        output_sha256={f"{name}.csv": sha(out/f"{name}.csv") for name in tables},
        packages=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__))
    (out/"manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False)+"\n",
                                    encoding="utf-8", newline="\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).with_name("data")/"behavior_inputs.csv")
    parser.add_argument("--curves", type=Path, default=ROOT/"results/q2/fusion/fitted_parameters.json")
    parser.add_argument("--q3-model", type=Path, default=ROOT/"results/q3/joint_model.json")
    parser.add_argument("--q3-export", type=Path, default=ROOT/"results/q3/q4_conditional_probabilities.csv")
    parser.add_argument("--out", type=Path, default=ROOT/"results/q2/structure_decision/decision")
    args = parser.parse_args()
    manifest = run(args.data, args.curves, args.q3_model, args.q3_export, args.out)
    print(json.dumps(dict(rows=manifest["rows"], q3_export_replay=manifest["q3_export_replay"]), ensure_ascii=False))


if __name__ == "__main__":
    main()
