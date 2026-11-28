"""Run fixed Q4 scenarios and shore diagnostics without refitting Q2 or Q3.

python -m q4.run
python -m q4.run --verify
"""
from argparse import ArgumentParser
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from q3.acoustic_adaptation import publish_file
from q3.acoustic_outputs import csv_export
from q3.conditional_followup import read_verified_events
from q3.joint import STATES, add_probs
from .source import SOURCE, MODEL_VERSION, source_identity

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "results/q4/shore_integration"
KEYS = ["Context", "CallType", "Distance", "Npenguins", "VocalNcallsBefore"]
P = [f"p_{i:03b}" for i in range(8)]
LOSSES = (0., .05, .10, .15, .20)
TAUS = (.50, .60, .70)
WEIGHTS = (.25, .50, .75)
KAPPA = .05
GOALS = {"contact": "vocal", "recruitment": "approach"}
VERSION = "q4-main-shore-integration-v2"
TOL = 2e-12


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)
                         + "\n", encoding="utf-8", newline="\n")


def protected_hashes():
    """Preserve all existing question code and numerical artifacts byte for byte."""
    return {p.relative_to(ROOT).as_posix(): sha(p)
            for folder in ("q1", "q2", "q3", "results/q1", "results/q2", "results/q3",
                           "results/q4/signal_scenarios")
            for p in sorted((ROOT / folder).rglob("*"))
            if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"}


def checked_output(out):
    out = Path(out).resolve()
    # Permit new directories outside results for temporary runs; never overwrite old analyses.
    results = ROOT / "results"
    if ROOT == out or ROOT.is_relative_to(out) or (out.is_relative_to(results)
                                                  and not out.is_relative_to(DEFAULT_OUT)):
        raise ValueError("Q4 output must not overwrite a prior question or results directory.")
    for folder in ("q1", "q2", "q3", "q4"):
        if out.is_relative_to(ROOT / folder):
            raise ValueError("Results cannot overwrite source code.")
    return out


def read_inputs(data=None):
    source_identity()
    d, data_hash = read_verified_events()
    record = json.loads((SOURCE / "joint_model.json").read_text(encoding="utf-8"))
    if record.get("input_sha256") != data_hash:
        raise ValueError("Selected Q3 artifact and Data02 disagree.")
    # Replaying registered derived rows avoids needing a new local path to public raw data.
    # When --data is supplied, its exact identity and raw columns are also checked.
    if data is not None:
        source = Path(data).resolve()
        if sha(source) != data_hash:
            raise ValueError("--data is not the original, unmodified Data02 input.")
        raw = pd.read_csv(source, keep_default_na=False, na_values=["", "NA"])
        pd.testing.assert_frame_equal(raw, d[raw.columns], check_dtype=False)
    base = pd.read_csv(SOURCE / "q4_conditional_probabilities.csv")
    if len(base) != 480 or base.duplicated(KEYS).any():
        raise ValueError("Expected the selected Q3's original 480 conditions.")
    return d, data_hash, base


def support_for_conditions(d, frame):
    """Add same-context control support to inherited natural-condition support."""
    result = frame.copy()
    grouped = d.groupby(["CallType", "Context"], observed=True)
    natural = grouped.agg(baseline_min=("VocalNcallsBefore", "min"),
                         baseline_max=("VocalNcallsBefore", "max"))
    limits = d.loc[d.CallType.eq("control")].groupby("Context").agg(
        control_distance_min=("Distance", "min"), control_distance_max=("Distance", "max"),
        control_group_min=("Npenguins", "min"), control_group_max=("Npenguins", "max"),
        control_baseline_min=("VocalNcallsBefore", "min"),
        control_baseline_max=("VocalNcallsBefore", "max"))
    result = result.merge(natural, on=["CallType", "Context"], how="left", validate="many_to_one")
    result = result.merge(limits, on="Context", how="left", validate="many_to_one")
    result["baseline_extrapolation"] = ~result.VocalNcallsBefore.between(
        result.baseline_min, result.baseline_max)
    result["control_extrapolation"] = ~(
        result.Distance.between(result.control_distance_min, result.control_distance_max)
        & result.Npenguins.between(result.control_group_min, result.control_group_max)
        & result.VocalNcallsBefore.between(result.control_baseline_min, result.control_baseline_max))
    result["comparison_supported"] = ~(result.distance_extrapolation | result.group_extrapolation
        | result.baseline_extrapolation | result.control_extrapolation)
    result["joint_covariate_support_guaranteed"] = False
    return result


def scenario_probabilities(model, d, base):
    support_columns = [c for c in base if c not in KEYS + P
                       and not c.startswith("p_") and c not in ("model", "model_version")]
    conditions = base[KEYS]
    support = support_for_conditions(d, base[KEYS + support_columns])
    blocks = []
    for loss in LOSSES:
        table = add_probs(conditions, model.predict(conditions, signal_loss=loss))
        for field in support.columns:
            if field not in KEYS:
                table[field] = support[field].to_numpy()
        table["signal_loss"] = loss
        table["fidelity_baseline"] = model.fidelity(conditions, signal_loss=0)
        table["fidelity"] = model.fidelity(conditions, signal_loss=loss)
        table["functional_union"] = table[P].to_numpy() @ ((STATES[:, 1] + STATES[:, 2]) > 0)
        table["model_version"] = VERSION
        table["occurrence_model_version"] = MODEL_VERSION
        blocks.append(table)
    return pd.concat(blocks, ignore_index=True)


def matched_control(table):
    fields = ["Context", "Distance", "Npenguins", "VocalNcallsBefore", "signal_loss"]
    control = table.loc[table.CallType.eq("control")].set_index(fields, verify_integrity=True)
    natural = table.loc[table.CallType.ne("control")].reset_index(drop=True)
    paired = control.reindex(pd.MultiIndex.from_frame(natural[fields])).reset_index()
    if paired[P].isna().any().any():
        raise ValueError("Missing same-condition sea-wave comparison.")
    return natural, paired


def function_tables(probabilities, clocks):
    from .timing import critical_time, control_time_bounds, SHORE_REFERENCE_SECONDS

    natural, control = matched_control(probabilities)
    functions, effectiveness = [], []
    for tau in TAUS:
        signal_pass = natural.fidelity.to_numpy() >= tau - TOL
        for goal, endpoint in GOALS.items():
            table = natural.drop(columns=P + [c for c in natural if c.startswith("p_")]).copy()
            pn, pc = natural[f"p_{endpoint}"].to_numpy(), control[f"p_{endpoint}"].to_numpy()
            delta = pn - pc
            table["tau"], table["goal"], table["kappa"] = tau, goal, KAPPA
            table["p60"], table["control_p60"], table["delta60"] = pn, pc, delta
            table["signal_pass"] = signal_pass
            table["pass_at_60"] = signal_pass & (delta >= KAPPA - TOL)
            table["pass_at_60_supported"] = table.pass_at_60 & table.comparison_supported
            details = [critical_time(value, clocks[endpoint], threshold=KAPPA, signal_pass=passed)
                       for value, passed in zip(delta, signal_pass)]
            detail = pd.DataFrame(details).rename(columns={"status": "critical_status"})
            for column in detail:
                table[column] = detail[column]
            table["delta_at_shore"] = clocks[endpoint].cdf(SHORE_REFERENCE_SECONDS) * delta
            bounds = control_time_bounds(pn, pc, clocks[endpoint], SHORE_REFERENCE_SECONDS)
            table["control_time_lower"], table["control_time_upper"] = bounds["lower"], bounds["upper"]
            table["shared_control_clock_assumed"] = True
            functions.append(table)
        # Weights express ecological priorities in probability-point units; H carries no benefit.
        for weight in WEIGHTS:
            table = natural[KEYS + ["signal_loss", "fidelity", "comparison_supported"]].copy()
            dv = natural.p_vocal.to_numpy() - control.p_vocal.to_numpy()
            da = natural.p_approach.to_numpy() - control.p_approach.to_numpy()
            table["tau"], table["contact_weight"], table["kappa"] = tau, weight, KAPPA
            table["contact_delta60"], table["recruitment_delta60"] = dv, da
            table["effectiveness60"] = weight * dv + (1-weight) * da
            table["signal_pass"] = signal_pass
            table["index_pass_at_60"] = signal_pass & (table.effectiveness60 >= KAPPA - TOL)
            table["both_functions_pass_at_60"] = signal_pass & (dv >= KAPPA - TOL) & (da >= KAPPA - TOL)
            table["index_pass_but_recruitment_fails"] = table.index_pass_at_60 & (da < KAPPA - TOL)
            table["index_pass_but_contact_fails"] = table.index_pass_at_60 & (dv < KAPPA - TOL)
            effectiveness.append(table)
    return pd.concat(functions, ignore_index=True), pd.concat(effectiveness, ignore_index=True)


def timing_tables(probabilities, clocks):
    from .timing import thin_joint, functional_union_bounds, expected_responders, SHORE_REFERENCE_SECONDS

    times = (0., 3., 10., SHORE_REFERENCE_SECONDS, 30., 60.)
    timed, counts = [], []
    original = probabilities[P].to_numpy()
    for time in times:
        frame = add_probs(probabilities[KEYS + ["signal_loss", "fidelity", "comparison_supported"]],
                          thin_joint(original, clocks, time))
        frame["available_time_s"] = time
        frame["time_assumption"] = "conditional_independent_onsets_shared_clocks"
        bounds = functional_union_bounds(original, clocks, time)
        for name, value in bounds.items():
            frame[f"functional_union_{name}"] = value
        timed.append(frame)
        if time == 60.:
            for xi in (0., .25, .5, .75, 1.):
                count = frame[KEYS + ["signal_loss", "comparison_supported"]].copy()
                count["xi"] = xi
                count["p_at_least_one_function"] = bounds["independent"]
                for key, value in expected_responders(bounds["independent"], frame.Npenguins.to_numpy(), xi).items():
                    count[key] = value
                counts.append(count)
    return pd.concat(timed, ignore_index=True), pd.concat(counts, ignore_index=True)


def time_regions(model, probabilities, clocks):
    """A deterministic display grid, not a search, fit or continuous-boundary approximation."""
    from .timing import SHORE_REFERENCE_SECONDS

    conditions = probabilities.loc[probabilities.signal_loss.eq(0) & probabilities.Context.eq("commuting")
        & probabilities.Distance.eq(100), KEYS + ["comparison_supported"]].reset_index(drop=True)
    natural = conditions.loc[conditions.CallType.ne("control")].reset_index(drop=True)
    control = conditions.loc[conditions.CallType.eq("control")]
    p_control = model.predict(control) @ STATES
    times = np.sort(np.r_[np.arange(61, dtype=float), SHORE_REFERENCE_SECONDS])
    rows = []
    for loss in np.linspace(0, .20, 21):
        p = model.predict(natural, signal_loss=float(loss)) @ STATES
        fidelity = model.fidelity(natural, signal_loss=float(loss))
        for tau in TAUS:
            for i, condition in natural.iterrows():
                for goal, j in (("contact", 1), ("recruitment", 2)):
                    g = clocks[GOALS[goal]].cdf(times)
                    delta = g * (p[i, j] - p_control[0, j])
                    rows.append(pd.DataFrame({**condition.to_dict(), "signal_loss": loss,
                        "tau": tau, "goal": goal, "kappa": KAPPA, "fidelity": fidelity[i],
                        "available_time_s": times, "p": g * p[i, j],
                        "control_p": g * p_control[0, j], "delta": delta,
                        "signal_pass": fidelity[i] >= tau - TOL,
                        "pass": (fidelity[i] >= tau - TOL) & (delta >= KAPPA - TOL)}))
    return pd.concat(rows, ignore_index=True)


def verify_tables(model, d, base, tables, clocks):
    from .timing import thin_joint, SHORE_REFERENCE_SECONDS

    probabilities = tables["probabilities"]
    if len(probabilities) != 5 * 480 or probabilities.duplicated(KEYS + ["signal_loss"]).any():
        raise ValueError("Scenario condition keys are incomplete or duplicated.")
    errors = []
    for loss, frame in probabilities.groupby("signal_loss", sort=True):
        p = frame[P].to_numpy()
        if not np.isfinite(p).all() or (p < 0).any():
            raise ValueError("Invalid state probabilities.")
        errors.append(float(abs(p.sum(axis=1)-1).max()))
        errors.append(float(abs(p-model.predict(frame, signal_loss=loss)).max()))
        for j, name in enumerate(("heads", "vocal", "approach")):
            errors.append(float(abs(p @ STATES[:, j]-frame[f"p_{name}"].to_numpy()).max()))
        errors.append(float(abs(model.fidelity(frame, signal_loss=loss)-frame.fidelity).max()))
        pd.testing.assert_frame_equal(frame[KEYS].reset_index(drop=True), base[KEYS], check_dtype=False)
        if loss == 0:
            errors.append(float(abs(p-base[P].to_numpy()).max()))
        control = frame.CallType.eq("control").to_numpy()
        errors.append(float(abs(p[control]-base.loc[control, P].to_numpy()).max()))
        # Both conditional A-group compositions remain fixed as signal quality changes.
        old_comp = base[P].to_numpy().reshape(-1, 4, 2)
        old_comp = old_comp / old_comp.sum(axis=1, keepdims=True)
        comp = p.reshape(-1, 4, 2)
        comp = comp / comp.sum(axis=1, keepdims=True)
        errors.append(float(abs(comp-old_comp).max()))
    support_columns = [name for name in base if name.startswith(("observed_", "distance_", "group_", "exact_", "stratum_", "support_"))]
    for _, frame in probabilities.groupby("signal_loss", sort=True):
        pd.testing.assert_frame_equal(frame[support_columns].reset_index(drop=True), base[support_columns], check_dtype=False)
    for t, frame in tables["timed_probabilities"].groupby("available_time_s", sort=False):
        p = frame[P].to_numpy()
        errors.append(float(abs(p.sum(axis=1)-1).max()))
        errors.append(float(abs(p-thin_joint(probabilities[P].to_numpy(), clocks, t)).max()))
        for j, endpoint in enumerate(("heads", "vocal", "approach")):
            errors.append(float(abs(p @ STATES[:, j]-probabilities[f"p_{endpoint}"].to_numpy()*clocks[endpoint].cdf(t)).max()))
        union = p @ ((STATES[:, 1] + STATES[:, 2]) > 0)
        errors.append(float(abs(union-frame.functional_union_independent).max()))
        if ((union < frame.functional_union_lower - TOL).any()
                or (union > frame.functional_union_upper + TOL).any()):
            raise ValueError("Union probability outside the timing dependence bounds.")
        if t == 60:
            errors.append(float(abs(p-probabilities[P].to_numpy()).max()))
    functions = tables["functions"]
    natural, control = matched_control(probabilities)
    identity = KEYS + ["signal_loss"]
    n_index = natural.set_index(identity, verify_integrity=True)
    c_index = control.assign(CallType=natural.CallType).set_index(identity, verify_integrity=True)
    for goal, endpoint in GOALS.items():
        rows = functions.loc[functions.goal.eq(goal)]
        index = pd.MultiIndex.from_frame(rows[identity])
        pn = n_index.loc[index, f"p_{endpoint}"].to_numpy()
        pc = c_index.loc[index, f"p_{endpoint}"].to_numpy()
        g = clocks[endpoint].cdf(SHORE_REFERENCE_SECONDS)
        for recorded, expected in ((rows.p60, pn), (rows.control_p60, pc), (rows.delta60, pn-pc),
                                   (rows.delta_at_shore, g*(pn-pc)),
                                   (rows.control_time_lower, g*pn-pc), (rows.control_time_upper, g*pn)):
            errors.append(float(abs(recorded.to_numpy()-expected).max()))
        np.testing.assert_array_equal(rows.signal_pass, rows.fidelity >= rows.tau-TOL)
        np.testing.assert_array_equal(rows.pass_at_60, rows.signal_pass & (rows.delta60 >= KAPPA-TOL))
    effective = tables["effectiveness"]
    index = pd.MultiIndex.from_frame(effective[identity])
    nv, cv = n_index.loc[index, "p_vocal"].to_numpy(), c_index.loc[index, "p_vocal"].to_numpy()
    na, ca = n_index.loc[index, "p_approach"].to_numpy(), c_index.loc[index, "p_approach"].to_numpy()
    weighted = effective.contact_weight.to_numpy()*(nv-cv)+(1-effective.contact_weight.to_numpy())*(na-ca)
    errors.append(float(abs(effective.effectiveness60.to_numpy()-weighted).max()))
    np.testing.assert_array_equal(effective.index_pass_at_60, effective.signal_pass & (weighted >= KAPPA-TOL))
    np.testing.assert_array_equal(effective.both_functions_pass_at_60,
                                  effective.signal_pass & (nv-cv >= KAPPA-TOL) & (na-ca >= KAPPA-TOL))
    responders = tables["expected_responders"]
    index = pd.MultiIndex.from_frame(responders[identity])
    original_union = probabilities.set_index(identity, verify_integrity=True).loc[index, "functional_union"].to_numpy()
    for column, expected in (("lower", original_union),
                             ("upper", original_union*responders.Npenguins.to_numpy()),
                             ("expected", original_union*(1+(responders.Npenguins.to_numpy()-1)*responders.xi.to_numpy()))):
        errors.append(float(abs(responders[column].to_numpy()-expected).max()))
    for row in functions.itertuples():
        if row.critical_status in ("at_zero", "sufficient"):
            clock = clocks[GOALS[row.goal]]
            if not row.signal_pass or clock.cdf(row.required_time_s)*row.delta60 < KAPPA-TOL:
                raise ValueError("Reported critical time is not sufficient.")
            earlier = clock.support[clock.support < row.required_time_s]
            if len(earlier) and np.any(clock.cdf(earlier)*row.delta60 >= KAPPA-TOL):
                raise ValueError("Reported critical time is not the first passing time.")
        elif np.isfinite(row.required_time_s):
            raise ValueError("A failed scenario was assigned a finite critical time.")
    if max(errors) > TOL:
        raise ValueError(f"Incoherent Q4 probabilities: maximum error {max(errors)}")
    return {"passed": True, "maximum_probability_error": max(errors),
            "scenario_rows": len(probabilities), "timed_eight_state_rows": len(tables["timed_probabilities"]),
            "formal_event_counts": {"heads": 68, "vocal": 85, "approach": 23},
            "baseline_matches_selected_q3": True, "conditional_compositions_fixed_under_signal_loss": True,
            "control_distribution_fixed": True, "inherited_support_preserved": True,
            "critical_times_are_first_passing_times": True,
            "weighted_effectiveness_and_participation_checked": True,
            **verify_boundaries(model, d, tables["boundaries"], clocks), "new_q2_q3_fits_or_tuning": 0}


def verify_boundaries(model, observations, table, clocks, expected_rows=1350):
    """Replay stored pass intervals, their gaps and endpoint/radius semantics."""
    from .boundary import matched_support, net_probability

    supports = matched_support(observations).set_index(["CallType", "Context"])
    boundary_keys = ["CallType", "Context", "signal_loss", "tau", "goal", "available_time_s"]
    if len(table) != expected_rows or table.duplicated(boundary_keys).any():
        raise ValueError("The fixed continuous-boundary scenarios are incomplete or duplicated.")
    checked = 0
    for row in table.itertuples():
        source = supports.loc[(row.CallType, row.Context)]
        if row.support_status != source.support_status:
            raise ValueError("Boundary support status differs from both playback arms.")
        for field in ("support_min_m", "support_max_m", "group_min", "group_max", "baseline_min", "baseline_max"):
            if getattr(row, field) != source[field]:
                raise ValueError(f"Boundary support changed: {field}")
        intervals = json.loads(row.joint_pass_intervals)
        if row.joint_status == "unsupported":
            if source.support_status == "supported_marginal_bounds" or intervals or np.isfinite(row.joint_radius_m):
                raise ValueError("Invalid unsupported range.")
            continue
        lo, hi = row.support_min_m, row.support_max_m
        if any(not lo <= a <= b <= hi for a, b in intervals):
            raise ValueError("A reported interval exceeds its observed support.")
        edges = sorted(set([lo, hi, *[v for interval in intervals for v in interval]]))
        probes = np.array(sorted(set(edges + [(a+b)/2 for a, b in zip(edges[:-1], edges[1:])])))
        conditions = pd.DataFrame(dict(CallType=row.CallType, Context=row.Context, Distance=probes,
                                        Npenguins=8, VocalNcallsBefore=0))
        cue = model.fidelity(conditions, row.signal_loss)
        net = net_probability(model, row.CallType, row.Context, probes, row.signal_loss, row.contact_weight,
                              clocks["vocal"].cdf(row.available_time_s), clocks["approach"].cdf(row.available_time_s))
        margin = np.minimum(cue-row.tau, net-row.kappa)
        for distance, value in zip(probes, margin):
            inside = any(a-1e-8 <= distance <= b+1e-8 for a, b in intervals)
            if inside and value < -2e-10 or not inside and value > 2e-10:
                raise ValueError("A stored boundary interval or intervening gap disagrees with predictions.")
        near_pass = bool(margin[0] >= -2e-10)
        if row.joint_status == "below_near":
            if near_pass or np.isfinite(row.joint_radius_m):
                raise ValueError("Near-end failure incorrectly has a passing radius.")
            later = intervals
        else:
            if not near_pass or not intervals or abs(intervals[0][0]-lo) > 1e-7:
                raise ValueError("First passing component is not connected to the near endpoint.")
            if abs(intervals[0][1]-row.joint_radius_m) > 1e-7:
                raise ValueError("Radius is not the first near-connected upper endpoint.")
            if (row.joint_status == "right_censored") != (abs(row.joint_radius_m-hi) <= 1e-7):
                raise ValueError("Right censoring and observed support disagree.")
            later = intervals[1:]
        if json.loads(row.joint_later_intervals) != later:
            raise ValueError("Re-entry intervals are inconsistent.")
        checked += 1
    return {"continuous_boundary_rows": len(table), "supported_ranges_replayed": checked,
            "continuous_first_failure_reentry_and_support_checked": True}


def code_hashes():
    return {p.relative_to(ROOT).as_posix(): sha(p) for folder in (ROOT / "q4", ROOT / "q3", ROOT / "q2")
            for p in sorted(folder.rglob("*.py")) if "__pycache__" not in p.parts}


def source_hashes():
    paths = ["results/q3/derived_events.csv", "results/q3/joint_model.json",
             "results/q3/acoustic_adaptation/joint_model.json", "results/q2/fusion/fitted_parameters.json",
             "results/q3/conditional_followup/joint_model.json",
             "results/q3/conditional_gate_trial/joint_model.json",
             "results/q3/conditional_gate_trial/q4_conditional_probabilities.csv",
             "results/q3/conditional_gate_trial/shared_time_q4.csv",
             "results/q3/conditional_gate_trial/joint_oof.csv",
             "results/q3/conditional_gate_trial/run_manifest.json",
             "q3/source_migrations.json",
             *[f"q4/data/noise_stony_point/DataTable_analysis{i}.csv" for i in (1, 2, 3)]]
    return {name: sha(ROOT / name) for name in paths}


def run(out=DEFAULT_OUT, data=None, figures=True):
    from .acoustic import SignalScenario
    from .boundary import boundary_table
    from .timing import clocks_from_events, SHORE_REFERENCE_SECONDS
    from .shore import export as export_shore
    from .shore_outputs import build_tables, verify_shore_tables, check_q3_time_handoff

    out = checked_output(out)
    if not figures and (out / "figures").exists():
        raise ValueError("--no-figures requires a fresh output directory; existing figures could become stale.")
    protected = protected_hashes()
    d, data_hash, base = read_inputs(data)
    model = SignalScenario()
    clocks = clocks_from_events(d)
    print("Q4: replaying the selected Q3; no refit", flush=True)
    probs = scenario_probabilities(model, d, base)
    functions, effectiveness = function_tables(probs, clocks)
    timed, counts = timing_tables(probs, clocks)
    tables = dict(probabilities=probs, functions=functions, effectiveness=effectiveness,
                  timed_probabilities=timed, expected_responders=counts,
                  time_regions=time_regions(model, probs, clocks))
    tables["clocks"] = pd.concat([pd.DataFrame({"endpoint": name, "time_s": clock.support,
        "cdf": clock.cdf(clock.support), "n_events": len(clock.times)}) for name, clock in clocks.items()], ignore_index=True)
    print("Q4: isolating continuous signal and functional boundaries", flush=True)
    tables["boundaries"] = boundary_table(model, d,
        {goal: clocks[endpoint].cdf for goal, endpoint in GOALS.items()}, LOSSES, TAUS,
        kappa=KAPPA, weights=WEIGHTS, times=(60., SHORE_REFERENCE_SECONDS))
    checks = verify_tables(model, d, base, tables, clocks)
    with TemporaryDirectory(prefix="q4-signal-") as temp:
        stage = Path(temp)
        print("Q4: propagating each observed shore-video budget through the same eight states", flush=True)
        shore_tables, shore_summary = export_shore(stage / "shore")
        tables.update(build_tables(model, d, probs, clocks, shore_tables, shore_summary))
        checks.update(check_q3_time_handoff(base, clocks))
        checks.update(verify_shore_tables(model, d, tables, clocks, shore_tables, shore_summary))
        for name, table in tables.items():
            csv_export(table, stage / f"{name}.csv")
        if figures:
            from .figures import render
            from .shore_figures import render as render_shore
            render(stage)
            render_shore(stage)
        write_json(stage / "validation.json", checks)
        manifest = {"version": VERSION, "base_revision": "9879d20939055e4fe3dbc5f34193d92c5cfe6835",
            "main_revision": "9879d20939055e4fe3dbc5f34193d92c5cfe6835",
            "prior_q4_revision": "0408721",
            "q3_source_identity": model.source_identity,
            "shore": shore_summary,
            "data02_sha256": data_hash, "input_mode": "verified_original_derived_events",
            "original_raw_checked": data is not None,
            "package_versions": {name: version(name) for name in ("numpy", "pandas", "scipy", "matplotlib")},
            "source_sha256": source_hashes(), "code_sha256": code_hashes(),
            "scenarios": {"signal_losses": LOSSES, "recognition_requirements": TAUS,
                "minimum_excess_probability": KAPPA, "contact_weights": WEIGHTS,
                "available_time_boundary_s": [60., SHORE_REFERENCE_SECONDS],
                "shore_transfer_fractions": [0., .5, 1.],
                "shore_aggregation": ["pooled", "video_mixture"]},
            "interpretation": {"signal_input": "F_loss=(1-loss)*F; all physical covariates held fixed",
                "threshold": "decision requirement, not an additional probability gate",
                "reference": "same-context sea-wave distribution; no model of noise-induced control changes",
                "time": "conditional independent onset thinning; shared clocks for natural and control",
                "effectiveness": "w*(P_vocal-P_control_vocal)+(1-w)*(P_approach-P_control_approach)",
                "q3_evidence": "post-selection same-data comparisons; stable prediction superiority not established",
                "shore_time": "external illustrative reference; average complete-video transition matrices, not average time",
                "shore_selection": "67 of 100 individuals in 18 of 19 videos have complete budgets; missing subjects are not imputed as zero loss"},
            "protected_file_count": len(protected), "protected_sha256": protected,
            "output_sha256": {p.relative_to(stage).as_posix(): sha(p) for p in sorted(stage.rglob("*")) if p.is_file()}}
        if protected != protected_hashes():
            raise RuntimeError("An existing question file changed during Q4 execution.")
        write_json(stage / "run_manifest.json", manifest)
        # Publish from target-directory temporary files so Windows permissions are inherited.
        for file in sorted(stage.rglob("*")):
            if file.is_file() and file.name != "run_manifest.json":
                publish_file(file, out / file.relative_to(stage), stage.name)
        publish_file(stage / "run_manifest.json", out / "run_manifest.json", stage.name)
    print(json.dumps(checks, ensure_ascii=False), flush=True)
    return checks


def verify(out=DEFAULT_OUT, data=None):
    from .acoustic import SignalScenario
    from .timing import clocks_from_events
    from .shore import analyze
    from .shore_outputs import verify_shore_tables, check_q3_time_handoff

    out = checked_output(out)
    manifest = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("version") != VERSION:
        raise ValueError("Unexpected Q4 result version.")
    observed_files = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}
    if observed_files != set(manifest["output_sha256"]) | {"run_manifest.json"}:
        raise ValueError("The output directory contains missing or unregistered files from another run.")
    for kind, root in (("source_sha256", ROOT), ("code_sha256", ROOT), ("protected_sha256", ROOT),
                       ("output_sha256", out)):
        for relative, expected in manifest[kind].items():
            path = (root / relative).resolve()
            if not path.is_relative_to(root) or sha(path) != expected:
                raise ValueError(f"Changed {kind}: {relative}")
    d, data_hash, base = read_inputs(data)
    if data_hash != manifest["data02_sha256"]:
        raise ValueError("Data identity changed.")
    # Exact empirical-CDF jumps require the saved 17-digit event times back,
    # rather than the default CSV parser's nearby floating-point approximation.
    tables = {p.stem: pd.read_csv(p, float_precision="round_trip") for p in out.glob("*.csv")}
    model, clocks = SignalScenario(), clocks_from_events(d)
    result = verify_tables(model, d, base, tables, clocks)
    shore_tables, shore_summary = analyze()
    result.update(check_q3_time_handoff(base, clocks))
    result.update(verify_shore_tables(model, d, tables, clocks, shore_tables, shore_summary))
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--data", type=Path, help="Optional original Data02 CSV for an extra identity check.")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--no-figures", action="store_true", help="Numerical run while preparing figures.")
    args = parser.parse_args()
    if args.verify:
        verify(args.out, args.data)
    else:
        run(args.out, args.data, not args.no_figures)


if __name__ == "__main__":
    main()
