"""Frozen conditional-rebuild predictions and continuous fourth-question boundaries."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from q2.research import decision_audit as da
from q2.research.functional import FrozenM7, METRICS, sha

from .conditional_rebuild import rebuild
from .joint import FEATURES, PAIRS, STATES, design


ROOT = Path(__file__).resolve().parents[1]
VERSION = "q3-conditional-rebuild-deploy-v1"
OLD_MODEL = ROOT / "results/q3/joint_model.json"
DONOR_MODEL = ROOT / "results/q3/acoustic_adaptation/joint_model.json"
CURVES = ROOT / "results/q2/fusion/fitted_parameters.json"
FOLLOWUP = ROOT / "results/q3/conditional_followup"


def _contact_terms(old_intercepts, old_slopes, donor_intercepts, donor_slopes, donor_gammas):
    """Expand the contact-probability numerator in the acoustic solver's basis.

    With D_a denoting the donor mass for A=a, Z_a the old conditional
    normalizer and V_a the old sum for vocal cells in that group, contact is
    (D_0 V_0 Z_1 + D_1 V_1 Z_0) / ((D_0 + D_1) Z_0 Z_1).
    Each expanded term has one donor cell and one old cell from each A group.
    """
    approach = STATES[:, 2]
    lookup = []
    for a in (0, 1):
        same = np.flatnonzero(approach == a)
        other = np.flatnonzero(approach != a)
        lookup.append(np.array(np.meshgrid(same, same, other, indexing="ij")).reshape(3, -1))
    j, i, k = np.concatenate(lookup, axis=1)
    return (
        donor_intercepts[j] + old_intercepts[i] + old_intercepts[k],
        donor_slopes[j] + old_slopes[i] + old_slopes[k],
        donor_gammas[j],
        STATES[i, 1],
    )


class ConditionalQ3:
    """Keep the old conditionals with the frozen M7 donor's approach marginal."""

    root_method = "Exact expanded contact numerator and original M7 recruitment solver"

    def __init__(self, old, donor, curves, shift):
        self.old = old
        self.donor = donor
        self.curves = curves
        self.no_approach_log_odds_shift = shift

    def predict(self, frame):
        natural = frame.CallType.ne("control").to_numpy()
        old = self.old.predict(frame)
        if not natural.any():
            return old
        p = rebuild(old, self.donor.predict(frame), natural)
        if self.no_approach_log_odds_shift == 0.:
            return p
        from .conditional_followup_fit import apply_tilt
        return apply_tilt(p, natural, self.no_approach_log_odds_shift)

    def probability(self, call, context, distance, goal):
        frame = pd.DataFrame(dict(CallType=call, Context=context, Distance=np.atleast_1d(distance),
                                  Npenguins=8., VocalNcallsBefore=0.))
        probabilities = self.predict(frame) @ STATES[:, da.GOALS[goal]]
        return float(probabilities[0]) if np.ndim(distance) == 0 else probabilities

    def _old_distance_terms(self, call, context):
        frame = pd.DataFrame([dict(CallType=call, Context=context, Distance=50.,
                                   Npenguins=8., VocalNcallsBefore=0.)])
        intercepts = (design(frame) @ self.old.beta @ STATES.T + PAIRS @ self.old.theta[-3:])[0]
        intercepts[0b110] += self.no_approach_log_odds_shift
        slopes = self.old.beta[FEATURES.index("log_distance_50")] @ STATES.T
        return intercepts, slopes

    def threshold_roots(self, call, context, goal, q, lower, upper):
        if goal not in da.GOALS:
            raise ValueError(f"Unknown Q4 goal: {goal}")
        if call == "control":
            return self.old.threshold_roots(call, context, goal, q, lower, upper)
        if goal == "recruitment":
            return self.donor.threshold_roots(call, context, goal, q, lower, upper)

        terms = _contact_terms(
            *self._old_distance_terms(call, context), *self.donor.model.distance_terms(call, context)
        )
        parameters = [[self.curves.curves[call, metric].params[key]
                       for key in ("a", "log_midpoint", "power")] for metric in METRICS]
        roots = da.acoustic_threshold_roots(*terms, q, lower, upper, parameters)
        if roots and not np.allclose(self.probability(call, context, roots, goal), q, atol=1e-10, rtol=0):
            raise ValueError("Conditional contact boundary does not reproduce the fitted probability.")
        return roots


def load_model(artifact_path):
    """Load the versioned adapter, checking the exact three frozen source artifacts."""
    record = json.loads(Path(artifact_path).read_text(encoding="utf-8"))
    if record.get("version") != VERSION:
        raise ValueError(f"Unsupported conditional model version: {record.get('version')}")
    for field, path in (("old_model_sha256", OLD_MODEL), ("donor_model_sha256", DONOR_MODEL),
                        ("frozen_m7_sha256", CURVES)):
        if record.get(field) != sha(path):
            raise ValueError(f"Conditional model input hash changed: {field}")
    shift = record.get("no_approach_log_odds_shift")
    if isinstance(shift, bool) or not isinstance(shift, (float, int)) or not np.isfinite(shift):
        raise ValueError("Expected a finite natural-sound no-approach log-odds shift.")
    curves = FrozenM7(CURVES)
    old = da.FrozenQ3(OLD_MODEL)
    donor = da.load_q3(DONOR_MODEL, curves)
    if not isinstance(donor, da.FrozenAcousticQ3):
        raise ValueError("The conditional model requires the frozen M7 approach donor.")
    return ConditionalQ3(old, donor, curves, float(shift))


def audit(model, frame, exported, out):
    """Recompute the fixed Q4 boundary scenarios in the new research directory."""
    out = Path(out).resolve()
    protected = ROOT / "results"
    if protected.is_relative_to(out) or (out.is_relative_to(protected) and not out.is_relative_to(FOLLOWUP)):
        raise ValueError("The conditional boundary audit cannot write to historical results.")
    before = {path.relative_to(ROOT).as_posix(): sha(path)
              for path in (OLD_MODEL, DONOR_MODEL, CURVES)}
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
    ranges = da.decision_ranges(model.curves, model, supports)
    tables = dict(support=supports, decision_ranges=ranges, rule_summary=da.summarize_rules(ranges),
                  call_rankings=da.rank_calls(ranges), functional_order=da.compare_functions(ranges),
                  envelope_requirements=da.envelope_table(model.curves))
    if any(sha(ROOT / path) != value for path, value in before.items()):
        raise RuntimeError("A frozen input changed during the conditional boundary audit.")
    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False, encoding="utf-8",
                     float_format="%.12g", lineterminator="\n")
    manifest = dict(
        version="q4-conditional-rebuild-boundaries-v1",
        no_approach_log_odds_shift=model.no_approach_log_odds_shift,
        input_sha256=before,
        q3_export_replay=replay,
        root_method=model.root_method,
        scenarios=dict(candidates=list(da.RULES), tau=list(da.TAUS), q=list(da.QS),
                       Npenguins=8, VocalNcallsBefore=0),
        rows={name: len(table) for name, table in tables.items()},
        output_sha256={f"{name}.csv": sha(out / f"{name}.csv") for name in tables},
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n",
                                       encoding="utf-8", newline="\n")
    return manifest
