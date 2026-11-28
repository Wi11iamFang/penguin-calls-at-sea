"""Reverse the selected Q4 recruitment criterion with fixed Q2/Q3 parameters.

Run with python research/q4_start_opportunity/opportunity/run.py from the repository.
Outputs are adjacent to this script. Distances use full-precision archived roots.
"""
from pathlib import Path
from hashlib import sha256
import json
import math
import sys

import numpy as np
import pandas as pd
from scipy.optimize import brentq

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT))
from q2.research.decision_audit import continuous_range
from q4.acoustic import SignalScenario
from q4.boundary import net_probability, net_threshold_roots

RESULTS = ROOT / "results/q4/shore_integration"
KAPPA = .05
TAU = .50
EPS = 2e-12


def check_connected(model, loss, required, target):
    """Confirm that satisfying the endpoint also covers the interval from 5 m."""
    fn = lambda d: net_probability(model, "flat", "commuting", d, loss, 0.,
                                   recruitment_retention=required)
    roots = net_threshold_roots(model, "flat", "commuting", loss, 0., KAPPA, 5., target,
                                recruitment_retention=required)
    section = continuous_range(fn, KAPPA, 5., target, roots)
    return section.status == "right_censored"


def read(filename):
    return pd.read_csv(filename, float_precision="round_trip")


def write(name, rows):
    pd.DataFrame(rows).to_csv(OUT / (name+".csv"), index=False, lineterminator="\n", float_format="%.16g")


def main():
    model = SignalScenario()
    budget_file = RESULTS / "shore/video_budgets.csv"
    trial_file = ROOT / "results/q3/derived_events.csv"
    boundary_file = RESULTS / "shore_boundaries.csv"
    budgets = read(budget_file).query("complete_budget").sort_values("remaining_seconds_full_transfer")
    losses = budgets.lost_fraction.to_numpy()
    times = 60*(1-losses)
    trials = read(trial_file)
    onsets = np.sort(trials.loc[trials.a_flag.eq(1), "time_approach"].to_numpy())
    n = len(losses)*len(onsets)
    if n != 18*23:
        raise ValueError("The frozen budgets or event definition changed.")
    def votes(t):
        return np.searchsorted(onsets, t, side="right")
    full_votes = votes(times)
    current_votes = int(full_votes.sum())
    r_now = current_votes / n
    b = read(boundary_file).query(
        "CallType=='flat' and Context=='commuting' and tau==.5 and goal=='recruitment'")
    old = b.query("aggregation=='pooled' and eta==1").set_index("signal_loss").joint_radius_m
    target = old.loc[0.]
    delta = lambda distance, loss: net_probability(model, "flat", "commuting", distance, loss, 0.)
    required = KAPPA/delta(target, 0.)
    required_votes = int(math.ceil(n*required-1e-9))
    assert required_votes == 396 and current_votes == 376
    acoustic = lambda d,l: model.fidelity(pd.DataFrame({"CallType":["flat"], "Distance":[d]}), l)[0]
    # The monotone M7 fidelity at the far endpoint is the worst within this window.
    # Different roles: fixed-distance tests versus each loss's own former radius.
    rows = []
    for label, distance, loss in [
        *[("fixed_target",d,l) for d in [50.,60.,target,70.] for l in (0.,.1,.2)],
        *[("own_pooled_boundary",old.loc[l],l) for l in (0.,.1,.2)],
    ]:
        advantage = delta(distance,loss)
        threshold = KAPPA/advantage
        possible = threshold <= 1+EPS
        signal = acoustic(distance,loss)
        feasible = bool(signal >= TAU-EPS and possible)
        connected = check_connected(model,loss,min(1.,threshold),distance) if feasible else False
        if feasible and not connected:
            raise ArithmeticError("Interior functional failure: endpoint inversion is insufficient.")
        need = int(math.ceil(threshold*n-1e-9))
        # TV-specific breakpoints: a recorded event counts exactly at equality.
        breaks = ((1-onsets[:,None]/60)/losses[None,:]).ravel()
        limit = min(1., np.sort(breaks)[-need]) if feasible else np.nan
        included = int((breaks >= limit-1e-12).sum()) if feasible else None
        just_after = int((breaks > limit+1e-12).sum()) if feasible and limit < 1 else None
        if feasible:
            assert included >= need and (just_after is None or just_after < need)
        rows.append(dict(scenario=label, target_m=distance,signal_loss=loss,
            fidelity=signal, signal_pass=signal>=TAU-EPS, net_approach_at_unrestricted_60=advantage,
            minimum_retention=threshold, full_time_feasible=feasible,
            continuous_from_5m_confirmed=connected, required_combinations=need if feasible else None,
            available_combinations=current_votes, shortfall=max(0,need-current_votes) if feasible else None,
            eta_max_closed=limit, combinations_at_limit=included, combinations_just_above=just_after))
    write("targets",rows)

    remaining_votes = int(full_votes[2:].sum())
    candidates = []
    for a in np.unique(np.r_[times[0],onsets[onsets>=times[0]]]):
        for b_time in np.unique(np.r_[times[1],onsets[onsets>=times[1]]]):
            count = remaining_votes + int(votes(a)+votes(b_time))
            if count >= required_votes:
                candidates.append((float(a),float(b_time),count))
    frontier = [(a,b_time,count) for a,b_time,count in candidates if not any(
        x<=a and y<=b_time and (x<a or y<b_time) for x,y,_ in candidates)]
    write("two_window_solutions",[dict(first_video=budgets.video.iloc[0],second_video=budgets.video.iloc[1],
        first_seconds=a, second_seconds=b_time, added_seconds_total=a+b_time-times[:2].sum(),
        combinations=count, total_combinations=n, retention=count/n,
        excess_at_target=(count/n)*delta(target,0.)) for a,b_time,count in sorted(frontier)])
    # A second, round distance illustrates how a smaller target changes the required time.
    change_rows = []
    for distance in [60.,target]:
        for label, replacement in [("observed",times[:2]), ("shortest_to_8",[8.,times[1]]),
                ("shortest_to_60",[60.,times[1]]), ("two_to_23",[23.,23.])]:
            count = remaining_votes+int(votes(np.asarray(replacement)).sum())
            achieved = count/n*delta(distance,0.)
            passed = achieved >= KAPPA-EPS
            if passed:
                assert check_connected(model,0.,count/n,distance)
            change_rows.append(dict(target_m=distance, change=label, first_s=replacement[0],
              second_s=replacement[1], combinations=count, retention=count/n,
              achieved_excess=achieved, continuous_target_reached=passed))
    write("time_changes",change_rows)
    # Direct replay of the exact inverse against the existing Q4 solver.
    for a,b_time,count in frontier:
        assert check_connected(model,0.,count/n,target)
    assert sum(full_votes[2:])==16*22
    write("video_counts",[dict(video=row.video,scored=row.n_scored,enrolled=row.n_enrolled,
        effective_seconds=t, original_starts_kept=int(count), difference_from_pooled=int(count)-22)
        for row,t,count in zip(budgets.itertuples(),times,full_votes)])
    # With full time available, even small additional signal loss can make the old distance unattainable.
    max_loss = brentq(lambda l: delta(target,l)-KAPPA,0.,.2)
    assert acoustic(target,max_loss) >= TAU and check_connected(model,max_loss,1.,target)
    metadata = dict(target_m=target,original_advantage=delta(target,0.),minimum_retention=required,
        current_retention=r_now,current_advantage_after_time=r_now*delta(target,0.),
        required_retained_count=required_votes,current_retained_count=current_votes,
        maximal_extra_signal_loss_with_full_time=max_loss, loss_ceiling_fidelity=acoustic(target,max_loss),
        frozen_input_sha256={p.relative_to(ROOT).as_posix():sha256(p.read_bytes()).hexdigest()
          for p in [budget_file,trial_file,boundary_file,ROOT/"results/q3/conditional_gate_trial/joint_model.json"]},
        estimated_new_parameters=0,
        units="Model scenarios cross 18 video budgets with 23 conditional sea onsets; the 414 cells share observations.",
        intervention="Only the two shortest budgets are hypothetically increased. Other 16 budgets and both empirical distributions fixed.",
        transfer="eta is the specified proportion of the observed shore loss applied to sea opportunity time, not an estimated effect.")
    (OUT/"summary.json").write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+"\n",encoding="utf-8",newline="\n")
    print("Feasible two-window frontier:",sorted(frontier))
    print("Maximum signal loss with full time window:",max_loss)


if __name__ == "__main__":
    main()
