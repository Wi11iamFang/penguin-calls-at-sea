"""Continuous Q3 boundaries for a frozen M7 approach model.

Q2 supplies the frozen curves, decision rules and interval semantics. Q3
isolates the extra nonlinear crossings induced by its acoustic occurrence model.
"""

import argparse
import json
import math
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import brentq
from scipy.special import expit

from q2.research import decision_audit as da
from q2.research.decision_audit import DISTANCE_TOL, VALUE_TOL, _unique, exponential_roots
from q2.research.functional import FrozenM7, METRICS, read_inputs, sha
from .joint import STATES


ROOT = Path(__file__).resolve().parents[1]
ACOUSTIC_VERSION = "q3-acoustic-joint-v1"
ACOUSTIC_OUT = ROOT / "results/q3/acoustic_adaptation/decision_audit"


def _multiply_bounds(low_a, high_a, low_b, high_b):
    products = np.array([low_a*low_b, low_a*high_b, high_a*low_b, high_a*high_b])
    return products.min(axis=0), products.max(axis=0)


def _sum_bounds(low, high):
    # A conservative floating-point margin, separate from a probability tie.
    error = 64*np.finfo(float).eps*np.maximum(abs(low), abs(high)).sum()
    return float(low.sum()-error), float(high.sum()+error)


class _AcousticThreshold:
    """Signed probability numerator for affine logits plus one frozen M7 mean."""
    def __init__(self, intercepts, slopes, gammas, mask, threshold, cue_parameters):
        vectors = np.array([intercepts, slopes, gammas, mask], dtype=float)
        if vectors.ndim != 2 or not vectors.shape[1] or not np.isfinite(vectors).all():
            raise ValueError("Expected finite aligned state coefficients")
        self.a, self.b, self.g, passing = vectors
        if not ((passing == 0.) | (passing == 1.)).all() or not 0. <= threshold <= 1.:
            raise ValueError("Invalid state mask or probability threshold")
        self.weights = passing - threshold
        self.cues = np.asarray(cue_parameters, float)
        if self.cues.shape != (3, 3) or not np.isfinite(self.cues).all():
            raise ValueError("Expected three finite M7 parameter triples")
        self.amplitude, self.midpoint, self.power = self.cues.T.copy()
        if (self.amplitude < 0.).any() or (self.amplitude > 1.).any() or (self.power <= 0.).any():
            raise ValueError("Invalid bounded sigmoid in the frozen M7 mean")
        self.amplitude /= len(self.cues)
        self.midpoint -= np.log(50.)

    def _sigmoids(self, x):
        return expit(self.power * (self.midpoint-x))

    def value_and_slope(self, x):
        sigmoid = self._sigmoids(x)
        fidelity = self.amplitude @ sigmoid
        fidelity_slope = -(self.amplitude*self.power) @ (sigmoid*(1.-sigmoid))
        logits = self.a + self.b*x + self.g*fidelity
        masses = np.exp(logits-logits.max())
        weighted = self.weights*masses
        # Scaling the numerator and its derivative by any positive factor
        # preserves their signs, zeros and bracketing.
        return float(weighted.sum()/masses.sum()), float(weighted @ (self.b+self.g*fidelity_slope))

    def _fidelity_bounds(self, left, right):
        low, high = self._sigmoids(right), self._sigmoids(left)
        curve_value = self.amplitude @ low, self.amplitude @ high
        first = lambda s: s*(1.-s)
        second = lambda s: first(s)*(1.-2.*s)
        first_endpoints = np.array([first(low), first(high)])
        first_low = first_endpoints.min(axis=0)
        first_high = np.maximum(first_endpoints.max(axis=0), first(np.clip(.5, low, high)))
        first_scale = self.amplitude*self.power
        curve_slope = -first_scale @ first_high, -first_scale @ first_low
        # The cubic logistic-curvature term has two interior extrema.
        critical = (3.+np.array([-1., 1.])*np.sqrt(3.))/6.
        curvature_points = np.array([second(low), second(high),
                                     *(second(np.clip(x, low, high)) for x in critical)])
        second_scale = first_scale*self.power
        curve_curvature = (second_scale @ curvature_points.min(axis=0),
                           second_scale @ curvature_points.max(axis=0))
        return curve_value, curve_slope, curve_curvature

    def bounds(self, left, right):
        """Enclose numerator and two derivatives on this log-distance interval."""
        fidelity, slope, curvature = self._fidelity_bounds(left, right)
        cue_a, cue_b = self.g*fidelity[0], self.g*fidelity[1]
        x_a, x_b = self.b*left, self.b*right
        log_low = self.a + np.minimum(cue_a, cue_b) + np.minimum(x_a, x_b)
        log_high = self.a + np.maximum(cue_a, cue_b) + np.maximum(x_a, x_b)
        normalizer = log_high.max()
        mass_low = np.exp(log_low-normalizer)
        mass_high = np.exp(log_high-normalizer)
        lo = np.where(self.weights >= 0, self.weights*mass_low, self.weights*mass_high)
        hi = np.where(self.weights >= 0, self.weights*mass_high, self.weights*mass_low)

        deriv_a, deriv_b = self.b+self.g*slope[0], self.b+self.g*slope[1]
        deriv_low, deriv_high = np.minimum(deriv_a, deriv_b), np.maximum(deriv_a, deriv_b)
        curvature_a, curvature_b = self.g*curvature[0], self.g*curvature[1]
        square_low = np.where((deriv_low <= 0.) & (deriv_high >= 0.), 0.,
                              np.minimum(deriv_low**2, deriv_high**2))
        second_low = square_low + np.minimum(curvature_a, curvature_b)
        second_high = np.maximum(deriv_low**2, deriv_high**2) + np.maximum(curvature_a, curvature_b)
        return (_sum_bounds(lo, hi), _sum_bounds(*_multiply_bounds(lo, hi, deriv_low, deriv_high)),
                _sum_bounds(*_multiply_bounds(lo, hi, second_low, second_high)), mass_high.sum())


def acoustic_threshold_roots(intercepts, slopes, gammas, mask, threshold, lower, upper, cue_parameters):
    """Isolate continuous crossings and tangent equalities without a distance grid.

    Intervals are discarded by numerator bounds, solved as strictly monotone
    by derivative bounds, or split at a unique extremum certified by curvature.
    Anything still unresolved at the distance tolerance raises explicitly.
    """
    if not np.isfinite([lower, upper]).all() or not 4. <= lower <= upper <= 256.:
        raise ValueError("Invalid support for the frozen M7 behavior model")
    if lower == upper:
        return []  # The caller evaluates its only supported distance directly.
    equation = _AcousticThreshold(intercepts, slopes, gammas, mask, threshold, cue_parameters)
    start, end = np.log(lower/50.), np.log(upper/50.)
    grouped = {}
    for i, key in enumerate(zip(equation.b, equation.g)):
        grouped.setdefault(key, []).append(i)
    active_groups = 0
    group_level_errors = []
    for indices in grouped.values():
        intercepts_group = equation.a[indices]
        weights_group = equation.weights[indices]
        masses_group = np.exp(intercepts_group-intercepts_group.max())
        signed_group = math.fsum(weights_group*masses_group)
        active_groups += signed_group != 0.
        group_level_errors.append(abs(signed_group)/math.fsum(masses_group))
    if max(group_level_errors) <= VALUE_TOL/2.:
        # Every group is within the equality tolerance and the full marginal
        # is a weighted average of these group probabilities at all distances.
        return []
    if active_groups <= 1:
        # All groups cancel (equality plateau), or one nonzero term remains.
        return []
    if np.ptp(equation.g) == 0.:
        # A common acoustic score cancels from the joint softmax.
        coefficients = equation.weights * np.exp(equation.a-equation.a.max())
        roots = exponential_roots(coefficients, equation.b, start, end)
        return [float(np.clip(50.*np.exp(x), lower, upper)) for x in roots]

    def value(x):
        return equation.value_and_slope(x)[0]

    def derivative(x):
        return equation.value_and_slope(x)[1]

    roots = [x for x in (start, end) if abs(value(x)) <= VALUE_TOL]

    def monotone_segment(a, b):
        fa, fb = value(a), value(b)
        if fa*fb < 0.:
            roots.append(brentq(value, a, b, xtol=1e-13))
        elif fa == 0. or fb == 0.:
            roots.extend(x for x, f in ((a, fa), (b, fb)) if f == 0.)

    pending = [(start, end)]
    while pending:
        a, b = pending.pop()
        level, slope, bend, denominator_bound = equation.bounds(a, b)
        if level[0] > VALUE_TOL*denominator_bound or level[1] < -VALUE_TOL*denominator_bound:
            continue
        if slope[0] > 0. or slope[1] < 0.:
            monotone_segment(a, b)
            continue
        if bend[0] > 0. or bend[1] < 0.:
            da, db = derivative(a), derivative(b)
            if da*db < 0.:
                mid = brentq(derivative, a, b, xtol=1e-13)
                if abs(value(mid)) <= VALUE_TOL:
                    roots.append(mid)
                # Use a single equality when the extremum is flat to the
                # existing probability tolerance, avoiding roundoff roots.
                if abs(value(mid)) > VALUE_TOL:
                    monotone_segment(a, mid)
                    monotone_segment(mid, b)
            else:
                roots.extend(x for x, d in ((a, da), (b, db))
                             if d == 0. and abs(value(x)) <= VALUE_TOL)
                monotone_segment(a, b)
            continue
        distance_a, distance_b = 50.*np.exp([a, b])
        if distance_b-distance_a <= DISTANCE_TOL:
            raise ValueError(f"Cannot isolate acoustic behavioral boundary on "
                             f"[{distance_a:.9g}, {distance_b:.9g}] m")
        mid = (a+b)/2.
        pending.extend([(mid, b), (a, mid)])
    return _unique(np.clip(50.*np.exp(_unique(roots)), lower, upper), tol=1e-8)


class FrozenAcousticQ3(da.FrozenQ3):
    """Evaluate the selected Q3 joint model with its bound frozen M7 basis."""
    root_method = "Interval bounds on the nonlinear threshold numerator and its first two derivatives"

    def __init__(self, path, record, curves):
        self.path = Path(path)
        self.record = record
        if record.get("method") != "acoustic" or record.get("frozen_m7_sha256") != curves.source_hash:
            raise ValueError("Unsupported Q3 acoustic model or mismatched frozen M7")
        from q3.acoustic_joint import AcousticJoint
        self.model = AcousticJoint.from_record(record, curves)
        self.curves = curves

    def predict(self, frame):
        return self.model.predict(frame)

    def threshold_roots(self, call, context, goal, q, lower, upper):
        intercepts, slopes, gammas = self.model.distance_terms(call, context)
        if call == "control":
            # The selected design gives control zero raw acoustic input.
            coefficients = (STATES[:, da.GOALS[goal]]-q)*np.exp(intercepts-intercepts.max())
            roots = exponential_roots(coefficients, slopes, np.log(lower/50.), np.log(upper/50.))
            roots = [float(np.clip(50.*np.exp(x), lower, upper)) for x in roots]
        else:
            parameters = [[self.curves.curves[call, metric].params[key]
                           for key in ("a", "log_midpoint", "power")] for metric in METRICS]
            roots = acoustic_threshold_roots(intercepts, slopes, gammas, STATES[:, da.GOALS[goal]],
                                             q, lower, upper, parameters)
        if roots and not np.allclose(self.probability(call, context, roots, goal), q, atol=1e-10, rtol=0):
            raise ValueError("Acoustic boundary does not reproduce the fitted probability")
        return roots


def load_q3(path, curves):
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    version = record.get("version")
    if version is None:
        return da.FrozenQ3(path)
    if version == ACOUSTIC_VERSION:
        return FrozenAcousticQ3(path, record, curves)
    raise ValueError(f"Unsupported frozen Q3 model version: {version}")


def boundary_tables(frozen, model, frame, exported):
    """Replay all eight probabilities and check observed support before solving."""
    replay = da.replay_export(model, exported)
    supports = da.support_table(frame)
    for row in supports.itertuples(index=False):
        export = exported.loc[exported.CallType.eq(row.CallType) & exported.Context.eq(row.Context)]
        fields = {"stratum_n": row.stratum_n, "distance_min": row.observed_distance_min_m,
                  "distance_max": row.observed_distance_max_m, "group_min": row.group_min,
                  "group_max": row.group_max}
        if export.empty or any(not np.allclose(export[name], value, rtol=0, atol=1e-12)
                               for name, value in fields.items()):
            raise ValueError(f"Q4 export support changed for {row.CallType}/{row.Context}.")
    ranges = da.decision_ranges(frozen, model, supports)
    tables = dict(support=supports, decision_ranges=ranges, rule_summary=da.summarize_rules(ranges),
                  call_rankings=da.rank_calls(ranges), functional_order=da.compare_functions(ranges),
                  envelope_requirements=da.envelope_table(frozen))
    return replay, tables


def run(behavior_path, curves_path, q3_model_path, q3_export_path, out=None):
    """Run the frozen acoustic joint audit, delegating additive models to Q2."""
    paths = {"behavior_inputs": Path(behavior_path), "behavior_source": Path(behavior_path).with_name("source.json"),
             "frozen_m7": Path(curves_path), "frozen_q3": Path(q3_model_path), "q3_export": Path(q3_export_path)}
    before = {name: sha(path) for name, path in paths.items()}
    frozen = FrozenM7(curves_path)
    model = load_q3(q3_model_path, frozen)
    if not isinstance(model, FrozenAcousticQ3):
        return da.run(behavior_path, curves_path, q3_model_path, q3_export_path,
                      Path(out) if out is not None else ROOT / "results/q2/structure_decision/decision")

    out = Path(out).resolve() if out is not None else ACOUSTIC_OUT
    protected = ROOT / "results"
    if protected.is_relative_to(out) or (out.is_relative_to(protected)
                                         and not out.is_relative_to(ACOUSTIC_OUT.parent)):
        raise ValueError("Acoustic audit outputs cannot overwrite historical Q2/Q3 results")
    replay, tables = boundary_tables(frozen, model, read_inputs(behavior_path), pd.read_csv(q3_export_path))
    if before != {name: sha(path) for name, path in paths.items()}:
        raise RuntimeError("A frozen input changed during the decision audit")
    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out/f"{name}.csv", index=False, encoding="utf-8", float_format="%.12g", lineterminator="\n")
    sources = ("q3/acoustic_boundary.py", "q3/acoustic_joint.py", "q3/joint.py",
               "q2/research/decision_audit.py", "q2/research/functional.py", "q2/fusion_models.py", "q2/models.py")
    # A freshly fitted Q3 model and its export may live in a temporary build directory.
    input_paths = {key: (p.name if key in ("frozen_q3", "q3_export") or not p.resolve().is_relative_to(ROOT)
                         else p.resolve().relative_to(ROOT).as_posix()) for key, p in paths.items()}
    manifest = dict(
        version="q2-frozen-structure-decision-q3-acoustic-v1", input_hashes=before, input_paths=input_paths,
        frozen_inputs_unchanged=True, code_hashes={name: sha(ROOT/name) for name in sources},
        protocol_sha256=sha(ROOT/"q2/research/STRUCTURE_DECISION_PROTOCOL.md"), q3_export_replay=replay,
        scenarios=dict(candidates=list(da.RULES), tau=list(da.TAUS), q=list(da.QS), Npenguins=8,
                       VocalNcallsBefore=0, envelope_distances_m=list(da.DISTANCES)),
        numerical=dict(value_tolerance=VALUE_TOL, distance_tolerance_m=DISTANCE_TOL,
                       behavior_roots=model.root_method,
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
    parser.add_argument("--data", type=Path, default=ROOT/"q2/research/data/behavior_inputs.csv")
    parser.add_argument("--curves", type=Path, default=ROOT/"results/q2/fusion/fitted_parameters.json")
    parser.add_argument("--q3-model", type=Path, default=ACOUSTIC_OUT.parent/"joint_model.json")
    parser.add_argument("--q3-export", type=Path, default=ACOUSTIC_OUT.parent/"q4_conditional_probabilities.csv")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    manifest = run(args.data, args.curves, args.q3_model, args.q3_export, args.out)
    print(json.dumps(dict(rows=manifest["rows"], q3_export_replay=manifest["q3_export_replay"]), ensure_ascii=False))


if __name__ == "__main__":
    main()
