"""Export the conditional rebuild's Q4 probabilities and shared first-response curves."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from .acoustic_outputs import (
    CONDITIONS, DISTANCES, ENDPOINTS, OOF_SOURCE_FIELDS, PROBABILITIES, TIME_POINTS,
    TGRID, TOLERANCE, check_waiting_summaries, csv_export, empirical_check, held_out_timing,
    observed_endpoints, occurrence_table, oof_blocks, probabilities, scenario_timing,
)
from .conditional_rebuild import approach_masses, conditional_composition
from .joint import grid, support


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "q3"
MODEL_VERSION = "q3-conditional-rebuild-deploy-v1"


def _shared_time_input(d, oof):
    """Adapt the legacy in-memory selector while retaining the selected model's identity on disk."""
    missing = [field for field in OOF_SOURCE_FIELDS if field not in oof]
    if missing:
        event_rows = d.set_index("csv_line", verify_integrity=True).loc[oof.csv_line]
        oof = oof.assign(**{field: event_rows[field].to_numpy() for field in missing})
    if "p_any" not in oof:
        oof = oof.assign(p_any=oof[PROBABILITIES].to_numpy() @ ENDPOINTS["any"])
    return oof.assign(model="acoustic")


def _check_blocks(old, donor, rebuilt, natural, shift=None):
    if not np.allclose(rebuilt[~natural], old[~natural], atol=TOLERANCE, rtol=0):
        raise ValueError("The rebuilt model changed sea-wave probabilities.")
    p_a = approach_masses(rebuilt[natural])
    if not np.allclose(p_a, approach_masses(donor[natural]), atol=TOLERANCE, rtol=0):
        raise ValueError("The rebuilt approach marginal differs from the acoustic donor.")
    before, after = conditional_composition(old[natural]), conditional_composition(rebuilt[natural])
    if not np.allclose(before[:, :, 1], after[:, :, 1], atol=TOLERANCE, rtol=0):
        raise ValueError("The behavior composition conditional on approach changed.")
    non_joint_before, non_joint_after = before[:, :3, 0], after[:, :3, 0]
    if not np.allclose(non_joint_after/non_joint_after.sum(axis=1, keepdims=True),
                       non_joint_before/non_joint_before.sum(axis=1, keepdims=True),
                       atol=TOLERANCE, rtol=0):
        raise ValueError("The no-approach cells other than 110 changed relative shares.")
    if shift is not None and not np.allclose(after[:, 3, 0], expit(logit(before[:, 3, 0]) + shift),
                                              atol=TOLERANCE, rtol=0):
        raise ValueError("The no-approach 110 conditional probability differs from the selected shift.")


def _check_scenarios(d, model, out):
    full = pd.read_csv(out / "q4_conditional_probabilities.csv")
    representative = pd.read_csv(out / "joint_representative.csv")
    conditions = grid(range(5, 201, 5))
    expected_support = support(d, conditions, d.state_main)
    pd.testing.assert_frame_equal(full[CONDITIONS], conditions, check_dtype=False)
    pd.testing.assert_frame_equal(full[expected_support.columns], expected_support, check_dtype=False)
    if not np.allclose(probabilities(full), model.predict(conditions), atol=TOLERANCE, rtol=0):
        raise ValueError("Q4 probabilities did not replay the saved model.")
    if not full["model_version"].eq(MODEL_VERSION).all():
        raise ValueError("Q4 probabilities lack the reconstruction version.")
    pd.testing.assert_frame_equal(representative, full.loc[full.Distance.isin(DISTANCES)].reset_index(drop=True))
    old = pd.read_csv(RESULTS / "q4_conditional_probabilities.csv")
    donor = pd.read_csv(RESULTS / "acoustic_adaptation" / "q4_conditional_probabilities.csv")
    for reference in (old, donor):
        pd.testing.assert_frame_equal(full[CONDITIONS], reference[CONDITIONS], check_dtype=False)
        pd.testing.assert_frame_equal(full[expected_support.columns], reference[expected_support.columns],
                                      check_dtype=False)
    _check_blocks(probabilities(old), probabilities(donor), probabilities(full),
                  full.CallType.ne("control").to_numpy(), model.no_approach_log_odds_shift)
    return full, representative


def _check_oof_composition(oof):
    source = pd.read_csv(RESULTS / "conditional_rebuild" / "eight_state_oof.csv")
    keys = ["validation", "csv_line"]
    p = oof.set_index(keys, verify_integrity=True)
    old = source.loc[source.method.eq("old")].set_index(keys, verify_integrity=True).loc[p.index]
    donor = source.loc[source.method.eq("acoustic_rebuild")].set_index(keys, verify_integrity=True).loc[p.index]
    for reference in (old, donor):
        fields = ["fold", "expID", "pair_track", "CallType", "Context"]
        pd.testing.assert_frame_equal(p[fields], reference[fields], check_dtype=False)
    _check_blocks(old[PROBABILITIES].to_numpy(), donor[PROBABILITIES].to_numpy(), probabilities(p),
                  p.CallType.ne("control").to_numpy())


def _check_stored_times(d, oof, out, full, representative):
    curves = pd.read_csv(out / "shared_time_representative_curves.csv")
    horizon = pd.read_csv(out / "shared_time_q4.csv")
    rep_wait = pd.read_csv(out / "shared_time_representative.csv")
    held_time = pd.read_csv(out / "shared_time_oof.csv")
    held_clocks = pd.read_csv(out / "shared_time_fold_clocks.csv")
    events = observed_endpoints(d)
    if (len(curves) != len(representative) * len(TGRID) * len(events)
            or len(horizon) != len(full) * len(events)
            or len(held_time) != len(oof) * len(events)
            or len(held_clocks) != 2 * 5 * len(events) * len(TGRID)
            or curves.duplicated(CONDITIONS + ["endpoint", "time_s"]).any()):
        raise ValueError("Incomplete or duplicate Q3 shared-time outputs.")
    pd.testing.assert_frame_equal(rep_wait, horizon.loc[horizon.Distance.isin(DISTANCES)].reset_index(drop=True))
    time_reference = pd.read_csv(RESULTS / "acoustic_adaptation" / "shared_time_q4.csv")
    support_fields = [field for field in time_reference if field.startswith(
        ("observed_", "support_", "exact_", "zero_observed_")) or field.endswith("_extrapolation")]
    fields = CONDITIONS + ["endpoint", "endpoint_role", *support_fields]
    pd.testing.assert_frame_equal(horizon[fields], time_reference[fields], check_dtype=False)
    source = pd.read_csv(out / "shared_time_figure_source.csv")
    figure_scenario = (
        curves.Context.eq("commuting") & curves.Distance.eq(100)
        & curves.Npenguins.eq(8) & curves.VocalNcallsBefore.eq(0) & curves.endpoint.ne("any")
    )
    pd.testing.assert_frame_equal(source[curves.columns], curves.loc[figure_scenario].reset_index(drop=True))
    for name, (flags, times) in events.items():
        group = horizon.loc[horizon.endpoint.eq(name)].reset_index(drop=True)
        pd.testing.assert_frame_equal(group[CONDITIONS], full[CONDITIONS], check_dtype=False)
        p60 = full[f"p_{name}"].to_numpy()
        g = empirical_check(times[flags == 1])
        if not np.allclose(group.p60, p60, atol=TOLERANCE, rtol=0):
            raise ValueError(f"Stored Q4 time marginal differs for {name}.")
        check_waiting_summaries(group, p60, g)
        rep = curves.loc[curves.endpoint.eq(name)].merge(
            representative[CONDITIONS + [f"p_{name}"]], on=CONDITIONS,
            how="left", validate="many_to_one",
        )
        if (not np.array_equal(rep.time_s, np.tile(TGRID, len(representative)))
                or not np.allclose(rep.p60, rep[f"p_{name}"], atol=TOLERANCE, rtol=0)
                or not np.allclose(rep.shared_conditional_cdf, g[rep.time_s], atol=TOLERANCE, rtol=0)
                or not np.allclose(rep.shared_cdf, rep.p60 * g[rep.time_s], atol=TOLERANCE, rtol=0)):
            raise ValueError(f"Representative shared curves disagree with the joint probabilities: {name}.")
    for scheme, fold, train, test, held in oof_blocks(d, oof):
        for name, (flags, times) in events.items():
            key = held_time.validation.eq(scheme) & held_time.fold.eq(fold) & held_time.endpoint.eq(name)
            rows = held_time.loc[key].set_index("csv_line", verify_integrity=True).loc[held.csv_line]
            clock_key = (
                held_clocks.validation.eq(scheme) & held_clocks.fold.eq(fold) & held_clocks.endpoint.eq(name)
            )
            clock = held_clocks.loc[clock_key].sort_values("time_s")
            g = empirical_check(times[train][flags[train] == 1])
            p60 = held[f"p_{name}"].to_numpy()
            if (not np.array_equal(clock.time_s, TGRID)
                    or not np.array_equal(rows.event, flags[test])
                    or not np.allclose(rows.observed_or_censor_time_s, times[test], atol=TOLERANCE, rtol=0)
                    or not np.allclose(rows.p60, p60, atol=TOLERANCE, rtol=0)
                    or not rows.conditional_training_responders.eq(flags[train].sum()).all()
                    or not np.allclose(clock.shared_conditional_cdf, g, atol=TOLERANCE, rtol=0)):
                raise ValueError(f"Inconsistent held-out time inputs: {scheme}/{fold}/{name}.")
            check_waiting_summaries(rows, p60, g)
            for t_point in TIME_POINTS:
                if not np.allclose(rows[f"shared_F{t_point}"], p60 * g[t_point], atol=TOLERANCE, rtol=0):
                    raise ValueError(f"Inconsistent held-out F({t_point}): {scheme}/{fold}/{name}.")
    return {
        "q4_waiting_rows": len(horizon),
        "representative_time_rows": len(rep_wait),
        "representative_time_points": len(curves),
        "oof_time_rows": len(held_time),
        "oof_time_folds_train_only": True,
        "terminal_probability_equals_marginal": True,
        "time_support_matches_observations": True,
        "figure_source_matches_representative_curves": True,
        "any_scope": "Exploratory marginal clock. Intermediate joint timing is not modeled.",
    }


def validate(d, model, oof, out):
    """Verify the stored Q4, representative and held-out time tables."""
    d = d.reset_index(drop=True)
    out = Path(out)
    oof = _shared_time_input(d, oof)
    full, representative = _check_scenarios(d, model, out)
    _check_oof_composition(oof)
    return {
        "passed": True,
        "q4_rows": len(full),
        "representative_rows": len(representative),
        "support_matches_prior_outputs": True,
        "approach_matches_acoustic_donor_for_natural": True,
        "sea_wave_matches_original_eight_cells": True,
        **_check_stored_times(d, oof, out, full, representative),
    }


def export(d, model, oof, out):
    """Write one coherent occurrence/time bundle to the follow-up study directory."""
    from .conditional_followup_figure import render_shared_time

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    d = d.reset_index(drop=True)
    events = observed_endpoints(d)
    full = occurrence_table(d, model).assign(
        model="conditional_rebuild",
        model_version=MODEL_VERSION,
        no_approach_log_odds_shift=model.no_approach_log_odds_shift,
    )
    probabilities(full)
    representative = full.loc[full.Distance.isin(DISTANCES)].reset_index(drop=True)
    horizon, curves = scenario_timing(d, full, events)
    held_time, held_clocks = held_out_timing(d, _shared_time_input(d, oof), events)
    tables = {
        "q4_conditional_probabilities": full,
        "joint_representative": representative,
        "shared_time_q4": horizon,
        "shared_time_representative": horizon.loc[horizon.Distance.isin(DISTANCES)],
        "shared_time_representative_curves": curves,
        "shared_time_oof": held_time,
        "shared_time_fold_clocks": held_clocks,
    }
    for name, frame in tables.items():
        csv_export(frame, out / f"{name}.csv")
    render_shared_time(out, events, d, curves)
    checks = validate(d, model, oof, out)
    (out / "output_validation.json").write_text(
        json.dumps(checks, indent=2) + "\n", encoding="utf-8", newline="\n",
    )
    return checks
