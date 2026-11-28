"""Connect the selected mainline Q3 to complete-video shore time scenarios."""
import json

import numpy as np
import pandas as pd

from q3.acoustic_outputs import CONDITIONS as KEYS
from q3.joint import STATES, add_probs
from .boundary import boundary_table, net_probability
from .source import ROOT, SOURCE, MODEL_VERSION
from .timing import BEHAVIORS, VideoClockMixture, critical_time, thin_joint

P = [f"p_{i:03b}" for i in range(8)]
ETAS = (0., .5, 1.)
TAUS = (.5, .6, .7)
GOALS = {"contact": "vocal", "recruitment": "approach"}
TOL = 2e-12


def profiles(clocks, shore_tables, summary):
    complete = shore_tables["video_budgets"].loc[lambda d: d.complete_budget]
    for eta in ETAS:
        for name, losses, weights in (
            ("pooled", [summary["pooled_lost_fraction"]], [1.]),
            ("video_mixture", complete.lost_fraction.to_numpy(), complete.mixture_weight.to_numpy()),
        ):
            yield eta, name, VideoClockMixture(clocks, losses, eta, weights)


def check_q3_time_handoff(base, clocks):
    """Replay the primary clocks and waiting summaries from the adopted Q3 export."""
    exported = pd.read_csv(SOURCE / "shared_time_q4.csv")
    primary = exported.loc[exported.endpoint.isin(BEHAVIORS)]
    if len(primary) != 3 * 480:
        raise ValueError("Missing primary time outputs in mainline Q3.")
    maximum = 0.
    for name in BEHAVIORS:
        block = primary.loc[primary.endpoint.eq(name)].set_index(KEYS).loc[pd.MultiIndex.from_frame(base[KEYS])]
        p60 = base[f"p_{name}"].to_numpy()
        maximum = max(maximum, float(abs(block.p60.to_numpy()-p60).max()))
        for time in (0, 3, 10, 30, 60):
            g = clocks[name].cdf(time)
            maximum = max(maximum, float(abs(block[f"shared_G{time}"]-g).max()),
                          float(abs(block[f"shared_F{time}"].to_numpy()-p60*g).max()))
        # The historical Q3 waiting table explicitly used one-second integration.
        rmst = 60 - p60 * clocks[name].cdf(np.arange(60)).sum()
        maximum = max(maximum, float(abs(block.shared_rmst60_s.to_numpy()-rmst).max()))
    if maximum > 2e-10:
        raise ValueError("Q4 occurrence/time inputs do not replay the mainline Q3 export.")
    return {"q3_mainline_time_rows_replayed": len(primary),
            "q3_time_and_waiting_maximum_error": maximum, "q3_occurrence_version": MODEL_VERSION}


def handoff_changes(probabilities):
    prior = pd.read_csv(ROOT / "results/q4/signal_scenarios/probabilities.csv", float_precision="round_trip")
    keys = KEYS + ["signal_loss"]
    old = prior.set_index(keys, verify_integrity=True).loc[pd.MultiIndex.from_frame(probabilities[keys])]
    changes = probabilities[keys].copy()
    for name in ("heads", "vocal", "approach"):
        changes[f"prior_{name}"] = old[f"p_{name}"].to_numpy()
        changes[f"main_{name}"] = probabilities[f"p_{name}"].to_numpy()
        changes[f"change_{name}_pp"] = 100 * (changes[f"main_{name}"] - changes[f"prior_{name}"])
    changes["maximum_cell_change"] = abs(probabilities[P].to_numpy()-old[P].to_numpy()).max(axis=1)
    return changes


def build_tables(model, observations, probabilities, clocks, shore_tables, summary):
    p60 = probabilities[P].to_numpy()
    complete = shore_tables["video_budgets"].loc[lambda d: d.complete_budget].reset_index(drop=True)
    video_rows, comparisons, state_rows, function_rows, ranges, waiting_rows, matrix_rows = [], [], [], [], [], [], []
    retained_tables = {}
    for eta, aggregation, profile in profiles(clocks, shore_tables, summary):
        retention = profile.retentions()
        retained_tables[eta, aggregation] = retention
        window_p = profile.apply(p60)
        keys = probabilities[KEYS + ["signal_loss", "fidelity", "comparison_supported",
                                      "distance_extrapolation", "group_extrapolation"]]
        table = add_probs(keys, window_p).assign(
            eta=eta, aggregation=aggregation, observation_window_s=60.,
            occurrence_model_version=MODEL_VERSION,
            time_assumption="independent_onsets_given_terminal_state_and_common_video_budget",
        )
        bounds = profile.union_bounds(p60)
        for field in ("lower", "independent", "upper"):
            table[f"functional_union_{field}"] = bounds[field]
        for i, name in enumerate(BEHAVIORS):
            table[f"retention_{name}"] = retention[i]
        state_rows.append(table)
        matrix = profile.at()
        matrix_rows.extend(dict(eta=eta, aggregation=aggregation, terminal_state=f"{i:03b}",
                                window_state=f"{j:03b}", probability=matrix[i, j])
                           for i in range(8) for j in range(8))
        if aggregation == "video_mixture":
            per_video = profile.video_retentions()
            times = profile.effective_times()
            for i, row in complete.iterrows():
                video_rows.extend(dict(eta=eta, video=row.video, weight=profile.weights[i],
                    endpoint=name, effective_time_s=times[i], conditional_retention=per_video[i, j],
                    lost_fraction=row.lost_fraction) for j, name in enumerate(BEHAVIORS))

        # Exact integration of the empirical wall-time curves for representative conditions.
        # Unlike the Q3 one-second summaries, non-integer event times stay exact here.
        represented = probabilities.Distance.isin([50, 100, 150])
        reps = probabilities.loc[represented].reset_index(drop=True)
        for name in BEHAVIORS:
            clock = profile.clock(name)
            nodes = clock.support
            area = float(np.diff(nodes) @ clock.cdf(nodes[:-1]))
            p = reps[f"p_{name}"].to_numpy()
            wait = reps[KEYS + ["signal_loss", "comparison_supported"]].copy()
            wait["endpoint"], wait["eta"], wait["aggregation"] = name, eta, aggregation
            wait["p60_original"] = p
            wait["p_within_wall_60"] = p * clock.cdf(60)
            wait["wall_rmst60_s"] = 60 - p * area
            wait["integration"] = "exact_step_cdf_in_wall_seconds"
            waiting_rows.append(wait)

        # Full state tables cover all 480 conditions; detailed time margins are
        # reported at the three established representative distances.
        natural = reps.loc[reps.CallType.ne("control")].reset_index(drop=True)
        match_keys = ["Context", "Distance", "Npenguins", "VocalNcallsBefore", "signal_loss"]
        controls = reps.loc[reps.CallType.eq("control")].set_index(match_keys, verify_integrity=True)
        control = controls.loc[pd.MultiIndex.from_frame(natural[match_keys])].reset_index()
        for goal, endpoint in GOALS.items():
            clock = profile.clock(endpoint)
            pn, pc = natural[f"p_{endpoint}"].to_numpy(), control[f"p_{endpoint}"].to_numpy()
            delta = pn-pc
            retained = clock.cdf(60)
            # Unknown control clocks still satisfy G_control(60 effective seconds)=1.
            # Other effective times may have any admissible control retention.
            full_weight = float(profile.weights[profile.effective_times() == 60].sum())
            for tau in TAUS:
                rows = natural[KEYS + ["signal_loss", "fidelity", "comparison_supported"]].copy()
                rows["eta"], rows["aggregation"], rows["goal"], rows["tau"] = eta, aggregation, goal, tau
                rows["kappa"] = .05
                rows["p60_original"], rows["control_p60_original"] = pn, pc
                rows["p_within_wall_60"], rows["control_p_within_wall_60"] = pn*retained, pc*retained
                rows["delta_original"], rows["delta_within_wall_60"] = delta, delta*retained
                rows["control_time_lower"] = pn*retained-pc
                rows["control_time_upper"] = pn*retained-pc*full_weight
                rows["signal_pass"] = rows.fidelity.ge(tau-TOL)
                rows["pass_within_wall_60"] = rows.signal_pass & rows.delta_within_wall_60.ge(.05-TOL)
                details = pd.DataFrame([critical_time(value, clock, .05, bool(passed))
                                        for value, passed in zip(delta, rows.signal_pass)])
                details = details.rename(columns={"status": "critical_status", "required_time_s": "required_wall_window_s",
                                                   "tolerable_time_loss_s": "tolerable_wall_window_loss_s"})
                for field in details:
                    rows[field] = details[field]
                function_rows.append(rows)

        range_table = boundary_table(model, observations,
            {goal: profile.clock(endpoint).cdf for goal, endpoint in GOALS.items()},
            sorted(probabilities.signal_loss.unique()), TAUS, times=(60.,))
        ranges.append(range_table.assign(eta=eta, aggregation=aggregation,
            time_interpretation="60 wall seconds with the stated shore allocation scenario"))
    for eta in ETAS:
        video_times = 60*(1-eta*complete.lost_fraction.to_numpy())
        for j, name in enumerate(BEHAVIORS):
            pooled, mixed = retained_tables[eta, "pooled"][j], retained_tables[eta, "video_mixture"][j]
            comparisons.append(dict(eta=eta, endpoint=name,
                pooled_time_s=60*(1-eta*summary["pooled_lost_fraction"]),
                mean_video_time_s=float(video_times.mean()), min_video_time_s=float(video_times.min()),
                max_video_time_s=float(video_times.max()), pooled_retention=pooled,
                mixture_retention=mixed, difference_pp=100*(mixed-pooled)))
    return dict(
        shore_probabilities=pd.concat(state_rows, ignore_index=True),
        shore_functions=pd.concat(function_rows, ignore_index=True),
        shore_waiting=pd.concat(waiting_rows, ignore_index=True),
        shore_boundaries=pd.concat(ranges, ignore_index=True),
        video_time_retention=pd.DataFrame(video_rows),
        time_method_comparison=pd.DataFrame(comparisons),
        shore_transition_matrices=pd.DataFrame(matrix_rows),
        main_handoff_changes=handoff_changes(probabilities),
    )


def verify_shore_tables(model, observations, tables, clocks, shore_tables, summary):
    from q4.run import verify_boundaries

    base = tables["probabilities"]
    original = base[P].to_numpy()
    all_p = tables["shore_probabilities"]
    errors = []
    boundary_checked = 0
    if (len(all_p) != len(base)*6 or all_p.duplicated(KEYS + ["signal_loss", "eta", "aggregation"]).any()):
        raise ValueError("Incomplete or duplicate video-mixture occurrence conditions.")
    for eta, aggregation, profile in profiles(clocks, shore_tables, summary):
        frame = all_p.loc[all_p.eta.eq(eta) & all_p.aggregation.eq(aggregation)].reset_index(drop=True)
        pd.testing.assert_frame_equal(frame[KEYS + ["signal_loss"]], base[KEYS + ["signal_loss"]], check_dtype=False)
        p = frame[P].to_numpy()
        # Independent replay: construct the weighted sum of individual-video outcomes.
        brute = sum(w*thin_joint(original, clocks, t)
                    for w, t in zip(profile.weights, profile.effective_times()))
        errors += [float(abs(p-brute).max()), float(abs(p.sum(axis=1)-1).max())]
        if (p < -TOL).any() or not np.isfinite(p).all():
            raise ValueError("Invalid mixed eight-state output.")
        if eta == 0:
            errors.append(float(abs(p-original).max()))
        saved_matrix = tables["shore_transition_matrices"].loc[
            lambda d: d.eta.eq(eta) & d.aggregation.eq(aggregation)]
        if len(saved_matrix) != 64:
            raise ValueError("Missing complete mixed-state transition matrix.")
        errors.append(float(abs(saved_matrix.probability.to_numpy().reshape(8, 8)-profile.at()).max()))
        for j, name in enumerate(BEHAVIORS):
            expected = base[f"p_{name}"].to_numpy()*profile.retentions()[j]
            errors += [float(abs(frame[f"p_{name}"].to_numpy()-expected).max()),
                       float(abs(p @ STATES[:, j]-expected).max())]
        union = p @ ((STATES[:, 1]+STATES[:, 2]) > 0)
        errors.append(float(abs(union-frame.functional_union_independent).max()))
        if ((union < frame.functional_union_lower-TOL).any()
                or (union > frame.functional_union_upper+TOL).any()):
            raise ValueError("Mixed function union outside video-level dependence bounds.")
        boundaries = tables["shore_boundaries"].loc[lambda d: d.eta.eq(eta) & d.aggregation.eq(aggregation)]
        # Main validator expects two times; checking a single external-time
        # scenario is the same interval test with an explicit row count.
        result = verify_boundaries(model, observations, boundaries,
                                   {name: profile.clock(name) for name in BEHAVIORS}, expected_rows=675)
        boundary_checked += result["supported_ranges_replayed"]

        details = tables["shore_functions"].loc[lambda d: d.eta.eq(eta) & d.aggregation.eq(aggregation)]
        for row in details.itertuples():
            clock = profile.clock(GOALS[row.goal])
            expected = row.delta_original*clock.cdf(60)
            errors.append(abs(expected-row.delta_within_wall_60))
            control_bounds = profile.control_bounds(row.p60_original, row.control_p60_original, GOALS[row.goal])
            errors += [abs(row.control_time_lower-control_bounds["lower"]),
                       abs(row.control_time_upper-control_bounds["upper"])]
            if row.critical_status in ("sufficient", "at_zero"):
                if not row.signal_pass or row.delta_original*clock.cdf(row.required_wall_window_s) < .05-TOL:
                    raise ValueError("A video-mixture time margin is not sufficient.")
                earlier = clock.support[clock.support < row.required_wall_window_s-1e-9]
                if len(earlier) and (row.delta_original*clock.cdf(earlier) >= .05-TOL).any():
                    raise ValueError("Video-mixture time margin is not the first feasible window.")
            elif np.isfinite(row.required_wall_window_s):
                raise ValueError("An infeasible mixture scenario has a finite time margin.")
        waiting = tables["shore_waiting"].loc[lambda d: d.eta.eq(eta) & d.aggregation.eq(aggregation)]
        for endpoint in BEHAVIORS:
            sub = waiting.loc[waiting.endpoint.eq(endpoint)]
            # Direct per-event clipped waiting, independent of the CDF integration implementation.
            event_times = clocks[endpoint].times[:, None]
            wall_times = np.divide(event_times, profile.fractions[None, :],
                out=np.full((len(event_times), len(profile.fractions)), np.inf),
                where=profile.fractions[None, :] > 0)
            wall_times[np.broadcast_to(event_times == 0, wall_times.shape)] = 0
            area = np.maximum(60-wall_times, 0).mean(axis=0) @ profile.weights
            rmst = 60-sub.p60_original.to_numpy()*area
            if not np.allclose(sub.wall_rmst60_s, rmst, rtol=0, atol=2e-10):
                raise ValueError("Stored wall-clock waiting is inconsistent with the exact event times.")
            errors.append(float(abs(sub.p_within_wall_60-sub.p60_original*profile.clock(endpoint).cdf(60)).max()))
    if max(errors) > TOL:
        raise ValueError(f"Video-mixture coherence error: {max(errors)}")
    changes = tables["main_handoff_changes"]
    if abs(changes.change_approach_pp).max() > 2e-10:
        raise ValueError("The Q3 gate adoption unexpectedly changed approach probabilities.")
    return {"shore_mixture_rows": len(all_p), "shore_budget_videos": summary["complete_videos"],
            "shore_incomplete_individuals_preserved": summary["unavailable_budgets"],
            "shore_fixed_diagnostic_models": 3, "shore_leave_video_folds": 18,
            "shore_full_state_transition_average_checked": True,
            "shore_exact_waiting_and_control_clock_bounds_checked": True,
            "shore_maximum_probability_error": max(errors),
            "shore_supported_ranges_replayed": boundary_checked,
            "zero_shore_transfer_recovers_mainline": True,
            "main_q3_approach_preserved": True}
