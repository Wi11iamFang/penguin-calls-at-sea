"""Continuous signal and net-response pass sets for Q4 operating scenarios."""
import math

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from q2.research import decision_audit as da
from q2.research.functional import CALLS, CONTEXTS, METRICS
from q3.acoustic_boundary import acoustic_threshold_roots
from .acoustic import check_loss


def _compact_signed_terms(intercepts, slopes, gammas, coefficients):
    vectors = np.asarray([intercepts, slopes, gammas, coefficients], dtype=float)
    if vectors.ndim != 2 or not vectors.shape[1] or not np.isfinite(vectors).all():
        raise ValueError("Finite, aligned exponential terms are required.")
    a, b, g, c = vectors
    grouped = {}
    for i in np.flatnonzero(c != 0):
        grouped.setdefault((b[i], g[i]), []).append(i)
    terms = []
    for (slope, gamma), indices in grouped.items():
        shift = a[indices].max()
        total = math.fsum(c[indices] * np.exp(a[indices] - shift))
        if total != 0:
            terms.append((shift + math.log(abs(total)), slope, gamma, np.sign(total)))
    return np.asarray(terms).reshape(-1, 4)


def signed_roots(intercepts, slopes, gammas, coefficients, lower, upper, parameters):
    """Isolate a signed exponential sum over the frozen mean-M7 basis.

    Equal slope/curvature terms are combined before root isolation, including
    exact cancellation. The numerator is then expressed as a positive-mass
    half-probability equation accepted by the existing interval solver.
    """
    if not np.isfinite([lower, upper]).all() or not 4 <= lower <= upper <= 256:
        raise ValueError("Continuous roots require 4 <= lower <= upper <= 256 metres.")
    terms = _compact_signed_terms(intercepts, slopes, gammas, coefficients)
    if len(terms) < 2 or lower == upper:
        return []
    a, b, g, sign = terms.T
    if np.ptp(g) == 0:
        c = sign * np.exp(a-a.max())
        roots = da.exponential_roots(c, b, np.log(lower/50), np.log(upper/50))
        return [float(np.clip(50*np.exp(x), lower, upper)) for x in roots]
    roots = acoustic_threshold_roots(a, b, g, (sign+1)/2, .5, lower, upper, parameters)
    return roots


def net_probability(model, call, context, distance, signal_loss, contact_weight,
                    contact_retention=1., recruitment_retention=1.):
    distances = np.atleast_1d(distance).astype(float)
    frame = pd.DataFrame(dict(CallType=call, Context=context, Distance=distances,
                              Npenguins=8, VocalNcallsBefore=0))
    control = frame.assign(CallType="control")
    mask = (contact_weight*contact_retention*da.STATES[:, 1] +
            (1-contact_weight)*recruitment_retention*da.STATES[:, 2])
    values = (model.predict(frame, signal_loss) - model.predict(control, signal_loss)) @ mask
    return float(values[0]) if np.ndim(distance) == 0 else values


def net_threshold_roots(model, call, context, signal_loss, contact_weight, cutoff,
                        lower, upper, contact_retention=1., recruitment_retention=1.,
                        Npenguins=8, VocalNcallsBefore=0):
    if Npenguins != 8 or VocalNcallsBefore != 0:
        raise ValueError("Continuous Q4 boundaries require a group of 8 with baseline 0.")
    values = [contact_weight, cutoff, contact_retention, recruitment_retention]
    if not np.isfinite(values).all() or not all(0 <= v <= 1 for v in values):
        raise ValueError("Weights, thresholds and retained fractions must lie in [0, 1].")
    check_loss(signal_loss)
    if call not in CALLS or context not in CONTEXTS:
        raise ValueError("A natural call and known context are required for a net-response boundary.")
    a, b, g, vocal, approach = model.distance_terms(call, context, signal_loss)
    ca, cb, cg, cvocal, capproach = model.distance_terms("control", context, signal_loss)
    natural_weight = contact_weight*contact_retention*vocal + (1-contact_weight)*recruitment_retention*approach
    control_weight = contact_weight*contact_retention*cvocal + (1-contact_weight)*recruitment_retention*capproach
    coefficients = (natural_weight[:, None] - control_weight[None, :] - cutoff).ravel()
    # Multiplication by the two strictly positive normalizers preserves roots.
    terms = ((a[:, None]+ca).ravel(), (b[:, None]+cb).ravel(),
             (g[:, None]+cg).ravel(), coefficients)
    parameters = [[model.curves.curves[call, metric].params[key]
                   for key in ("a", "log_midpoint", "power")] for metric in METRICS]
    roots = signed_roots(*terms, lower, upper, parameters)
    if roots:
        actual = net_probability(model, call, context, roots, signal_loss, contact_weight,
                                 contact_retention, recruitment_retention)
        if not np.allclose(actual, cutoff, atol=da.VALUE_TOL, rtol=0):
            raise ValueError("A Q4 boundary is unresolved at the net-probability equality tolerance.")
    return roots


def matched_support(observations):
    """Use both natural and same-context control ranges and group-size bounds."""
    table = da.support_table(observations)
    for index, row in table.iterrows():
        control = observations.loc[observations.CallType.eq("control") &
                                   observations.Context.eq(row.Context)]
        if control.empty:
            raise ValueError(f"No same-context control observations for {row.Context}.")
        lo, hi = float(control.Distance.min()), float(control.Distance.max())
        size_lo, size_hi = float(control.Npenguins.min()), float(control.Npenguins.max())
        baseline_lo, baseline_hi = float(control.VocalNcallsBefore.min()), float(control.VocalNcallsBefore.max())
        lower, upper = max(row.support_min_m, lo), min(row.support_max_m, hi)
        group_ok = bool(row.group_supported and size_lo <= 8 <= size_hi)
        baseline_ok = bool(row.baseline_supported and baseline_lo <= 0 <= baseline_hi)
        status = ("group_unsupported" if not group_ok else "baseline_unsupported" if not baseline_ok
                  else "distance_unsupported" if lower > upper else "supported_marginal_bounds")
        table.loc[index, ["support_min_m", "support_max_m", "group_supported",
                          "baseline_supported", "support_status"]] = [lower, upper, group_ok, baseline_ok, status]
        for field, value in {
            "control_n": len(control), "control_distance_min_m": lo, "control_distance_max_m": hi,
            "control_group_min": size_lo, "control_group_max": size_hi,
            "control_baseline_min": baseline_lo, "control_baseline_max": baseline_hi,
        }.items():
            table.loc[index, field] = value
    return table


def boundary_table(model, observations, clocks, losses, taus, kappa=.05,
                   weights=(.25, .5, .75), times=(60.,), Npenguins=8, VocalNcallsBefore=0):
    """Intersect continuous acoustic and weighted net-response pass sets."""
    if Npenguins != 8 or VocalNcallsBefore != 0:
        raise ValueError("The continuous reporting grid supports Npenguins=8 and baseline=0.")
    losses = tuple(check_loss(v) for v in losses)
    taus, times, weights = tuple(taus), tuple(times), tuple(weights)
    if not taus or not times or not losses:
        raise ValueError("At least one loss, fidelity threshold and response time is required.")
    if (not np.isfinite([kappa, *taus, *times, *weights]).all() or not 0 <= kappa <= 1
            or any(not 0 <= t <= 1 for t in taus) or any(not 0 <= t <= 60 for t in times)
            or any(not 0 < w < 1 for w in weights)):
        raise ValueError("Invalid fixed boundary scenario values.")
    goals = [(1., "contact"), (0., "recruitment"), *[(w, f"weighted_{w:g}") for w in weights]]
    retained = {}
    for time in times:
        rv, ra = float(clocks["contact"](time)), float(clocks["recruitment"](time))
        if not np.isfinite([rv, ra]).all() or not 0 <= rv <= 1 or not 0 <= ra <= 1:
            raise ValueError("Shared conditional time curves must return probabilities.")
        retained[time] = rv, ra
    supports = matched_support(observations)
    result = []
    for row in supports.to_dict("records"):
        call, context = row["CallType"], row["Context"]
        lower, upper = row["support_min_m"], row["support_max_m"]
        supported = row["support_status"] == "supported_marginal_bounds"
        for loss in losses:
            acoustic = {}
            if supported:
                def fidelity(d):
                    frame = pd.DataFrame(dict(CallType=call, Context=context, Distance=np.atleast_1d(d),
                                              Npenguins=8, VocalNcallsBefore=0))
                    return float(model.fidelity(frame, loss)[0])

                for tau in taus:
                    fa, fb = fidelity(lower)-tau, fidelity(upper)-tau
                    roots = [brentq(lambda d: fidelity(d)-tau, lower, upper, xtol=1e-10)] if fa*fb < 0 else []
                    roots += [d for d, value in ((lower, fa), (upper, fb)) if abs(value) <= da.VALUE_TOL]
                    acoustic[tau] = da.continuous_range(fidelity, tau, lower, upper, roots)
            for time in times:
                rv, ra = retained[time]
                for weight, goal in goals:
                    if supported:
                        roots = net_threshold_roots(model, call, context, loss, weight, kappa,
                                                    lower, upper, rv, ra)
                        fun = lambda d: net_probability(model, call, context, d, loss, weight, rv, ra)
                        behavior = da.continuous_range(fun, kappa, lower, upper, roots)
                    for tau in taus:
                        if supported:
                            a = acoustic[tau]
                            joint, limiter = da.intersect_ranges(a, behavior, lower, upper)
                        else:
                            a = behavior = joint = da.PassRange("unsupported", np.nan, [])
                            limiter = row["support_status"]
                        result.append(dict(
                            **row, signal_loss=loss, tau=tau, goal=goal, contact_weight=weight,
                            available_time_s=time, contact_retention=rv, recruitment_retention=ra,
                            kappa=kappa, Npenguins=8, VocalNcallsBefore=0, limiter=limiter,
                            **da._range_fields("acoustic", a), **da._range_fields("behavior", behavior),
                            **da._range_fields("joint", joint),
                        ))
    return pd.DataFrame(result)
