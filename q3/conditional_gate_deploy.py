"""Build time and Q4 interfaces after an accepted Q3 hunting-gate trial."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .acoustic_outputs import (
    CONDITIONS, DISTANCES, TOLERANCE, csv_export,
    held_out_timing, observed_endpoints, occurrence_table, probabilities,
    scenario_timing,
)
from .conditional_boundary import ConditionalQ3, audit, load_model as load_baseline_model
from .conditional_followup import check_recruitment, validate_boundaries
from .conditional_followup_figure import render_shared_time
from .conditional_followup_outputs import _check_stored_times, _shared_time_input
from .conditional_rebuild import approach_masses, sha
from .joint import grid, support


ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "results/q3/conditional_followup"
BASELINE_MODEL = BASELINE / "joint_model.json"
VERSION = "q3-hunting-gate-model-v1"
ACTIVE_A0 = [0b010, 0b100, 0b110]


class GatedConditionalQ3(ConditionalQ3):
    """Keep the approach margin and adjust only any response within A=0."""

    root_method = "Exact expanded contact numerator with hunting gate and original M7 recruitment solver"

    def __init__(self, baseline, beta, searching_center):
        super().__init__(baseline.old, baseline.donor, baseline.curves,
                         baseline.no_approach_log_odds_shift)
        self.beta = beta
        self.searching_center = searching_center

    def predict(self, frame):
        from .conditional_gate_fit import apply_gate

        return apply_gate(
            super().predict(frame), frame.CallType.ne("control").to_numpy(),
            frame.Context.eq("searching").to_numpy(), self.beta, self.searching_center,
        )

    def _old_distance_terms(self, call, context):
        intercepts, slopes = super()._old_distance_terms(call, context)
        if call != "control":
            intercepts[ACTIVE_A0] += self.beta * (int(context == "searching") - self.searching_center)
        return intercepts, slopes


def load_model(artifact_path):
    """Load a gate with the exact conditional follow-up model as its baseline."""
    record = json.loads(Path(artifact_path).read_text(encoding="utf-8"))
    if record.get("version") != VERSION:
        raise ValueError("Unsupported hunting-gate model version.")
    if record.get("baseline_model_sha256") != sha(BASELINE_MODEL):
        raise ValueError("The fitted gate's conditional baseline has changed.")
    beta, center = record.get("beta"), record.get("searching_center")
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           or not np.isfinite(value) for value in (beta, center)):
        raise ValueError("Expected finite gate coefficient and searching center.")
    if not 0 <= center <= 1:
        raise ValueError("The searching center must be a probability.")
    return GatedConditionalQ3(load_baseline_model(BASELINE_MODEL), float(beta), float(center))


def _check_blocks(before, after, natural):
    np.testing.assert_allclose(after[~natural], before[~natural], atol=TOLERANCE, rtol=0)
    np.testing.assert_allclose(approach_masses(after), approach_masses(before),
                               atol=TOLERANCE, rtol=0)
    np.testing.assert_allclose(after[:, 1::2], before[:, 1::2], atol=TOLERANCE, rtol=0)
    # The composition of the three active cells, given no approach, is fixed.
    a, b = (p[natural][:, ACTIVE_A0] for p in (before, after))
    np.testing.assert_allclose(b / b.sum(axis=1, keepdims=True),
                               a / a.sum(axis=1, keepdims=True), atol=TOLERANCE, rtol=0)


def validate(d, model, oof, out):
    """Replay predictions and check time curves, support, and continuous boundaries."""
    d = d.reset_index(drop=True)
    out = Path(out)
    full = pd.read_csv(out / "q4_conditional_probabilities.csv")
    representative = pd.read_csv(out / "joint_representative.csv")
    prior = pd.read_csv(BASELINE / "q4_conditional_probabilities.csv")
    conditions = grid(range(5, 201, 5))
    support_table = support(d, conditions, d.state_main)
    fields = CONDITIONS + list(support_table.columns) + ["vocal_definition", "approach_definition"]
    pd.testing.assert_frame_equal(full[fields], prior[fields], check_dtype=False)
    pd.testing.assert_frame_equal(full[CONDITIONS], conditions, check_dtype=False)
    pd.testing.assert_frame_equal(full[support_table.columns], support_table, check_dtype=False)
    pd.testing.assert_frame_equal(representative, full.loc[full.Distance.isin(DISTANCES)].reset_index(drop=True))
    if not full.model_version.eq(VERSION).all():
        raise ValueError("Q4 probability output uses an unexpected model version.")
    predicted = probabilities(full)
    np.testing.assert_allclose(predicted, model.predict(conditions), atol=TOLERANCE, rtol=0)
    _check_blocks(probabilities(prior), predicted, full.CallType.ne("control").to_numpy())

    keys = ["validation", "csv_line"]
    prior_oof = pd.read_csv(BASELINE / "joint_oof.csv").set_index(keys, verify_integrity=True).sort_index()
    current_oof = oof.set_index(keys, verify_integrity=True).sort_index()
    fields = ["fold", "state", "expID", "pair_track", "CallType", "Context"]
    pd.testing.assert_frame_equal(current_oof[fields], prior_oof[fields], check_dtype=False)
    _check_blocks(probabilities(prior_oof), probabilities(current_oof),
                  current_oof.CallType.ne("control").to_numpy())
    return {
        "passed": True,
        "q4_rows": len(full),
        "representative_rows": len(representative),
        "support_matches_prior_outputs": True,
        "approach_and_active_composition_unchanged": True,
        **_check_stored_times(d, _shared_time_input(d, oof), out, full, representative),
        **validate_boundaries(model, out),
        **check_recruitment(out),
    }


def export(d, model, oof, out):
    """Write a candidate bundle to a staging directory outside the results tree."""
    out = Path(out).resolve()
    protected = ROOT / "results"
    if protected.is_relative_to(out) or out.is_relative_to(protected):
        raise ValueError("Build the gate interface in a separate staging directory.")
    out.mkdir(parents=True, exist_ok=True)
    d = d.reset_index(drop=True)
    events = observed_endpoints(d)
    full = occurrence_table(d, model).assign(
        model="conditional_rebuild_hunting_gate", model_version=VERSION,
        no_approach_log_odds_shift=model.no_approach_log_odds_shift,
        gate_beta=model.beta, searching_center=model.searching_center,
    )
    representative = full.loc[full.Distance.isin(DISTANCES)].reset_index(drop=True)
    horizon, curves = scenario_timing(d, full, events)
    held_time, held_clocks = held_out_timing(d, _shared_time_input(d, oof), events)
    tables = {
        "q4_conditional_probabilities": full, "joint_representative": representative,
        "shared_time_q4": horizon,
        "shared_time_representative": horizon.loc[horizon.Distance.isin(DISTANCES)],
        "shared_time_representative_curves": curves,
        "shared_time_oof": held_time, "shared_time_fold_clocks": held_clocks,
    }
    for name, frame in tables.items():
        csv_export(frame, out / f"{name}.csv")
    render_shared_time(out, events, d, curves)
    audit(model, d, full, out / "boundary")
    return validate(d, model, oof, out)
