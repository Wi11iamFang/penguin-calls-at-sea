"""Q2 audits that do not invent source-recording identities.

The formal completion outer bounds apply ONLY to the fixed equal-distance-weight
PAVA + log2-linear interpolation pipeline (IR_LOG). For any admissible completed
cell means L <= y <= U, the chain-order least-squares isotonic projection is
coordinatewise order preserving. Positive-weight interpolation, mean/min
aggregation, and the connected pass-set endpoint preserve that order as well.
This bounds the output of this specified completed-data estimator. It does not
bound an unknown biological range or supply sampling coverage; nor does this
proof transfer automatically to refitted sigmoid or constrained spline models.

Raw arrays have axes (call, metric, comparison row, distance)=(3,3,300,7).
Rows are only anonymous comparison slots. The old 100-row-block calculation is
reproduced exclusively as a counterexample to assigning source IDs from order.
"""
from itertools import combinations, product
import json

import numpy as np
import pandas as pd

from .models import pool

DISTANCES = np.array([4., 8., 16., 32., 64., 128., 256.])
CALLS = ('flat', 'modulated', 'twovoice')
METRICS = ('spectrogram', 'amplitude_spectrum', 'envelope')
THRESHOLDS = (.5, .6, .7)
EPS = 1e-12


def _validate(raw):
    arr = np.asarray(raw, dtype=float)
    if arr.shape != (3, 3, 300, 7):
        raise ValueError(f'Expected raw (3,3,300,7), got {arr.shape}')
    if np.isinf(arr).any():
        raise ValueError('Infinite correlation is not a missing value')
    finite = arr[np.isfinite(arr)]
    if not len(finite) or (np.abs(finite) > 1).any():
        raise ValueError('Finite correlations must lie in [-1,1]')
    return arr


def summary_cells(raw):
    """Deterministic anonymous means and legal completion bounds, no row pairing.

    Summing sorted values gives exactly identical floating-point results after
    row permutations. Missing slots count in the 300-slot completion denominator;
    observed means retain the available-case denominator. Every cell needs at
    least one observed value for the descriptive point estimator.
    """
    a = np.sort(_validate(raw), axis=2)
    n = np.isfinite(a).sum(axis=2)
    if (n == 0).any():
        raise ValueError('An entire call/metric/distance cell is missing')
    totals = np.nansum(a, axis=2)
    missing = 300-n
    return dict(n_valid=n, missing=missing, sum=totals, mean=totals/n,
                completion_low=(totals-missing)/300,
                completion_high=(totals+missing)/300)


def pava_nodes(means):
    """Equal design-point weights; counts never become precision weights."""
    means = np.asarray(means, dtype=float)
    if means.shape[-1] != 7 or not np.isfinite(means).all():
        raise ValueError('Expected finite seven-distance responses')
    result = np.empty_like(means)
    for idx in np.ndindex(means.shape[:-1]):
        result[idx] = pool(DISTANCES, means[idx], centered=False)[1]
    return result


def _aggregate_knots(parts, rule, coordinate):
    """Exact knots for mean/min of three piecewise-linear component curves.

    A min of lines can switch components inside a distance interval. Merely
    joining the minima at original nodes is not generally the same function.
    Add every internal pairwise crossing, so all-rule inversion remains exact.
    """
    parts = np.asarray(parts, float)
    if parts.shape != (3, 7) or not np.isfinite(parts).all():
        raise ValueError('Expected finite (3 metrics, 7 distances) nodes')
    if coordinate not in ('distance', 'log2'):
        raise ValueError('coordinate must be distance or log2')
    x = DISTANCES if coordinate == 'distance' else np.log2(DISTANCES)
    if rule == 'mean':
        return x.copy(), parts.mean(axis=0)
    if rule in METRICS:
        return x.copy(), parts[METRICS.index(rule)].copy()
    if rule != 'all':
        raise ValueError(f'Unknown aggregation {rule}')
    xx, yy = [x[0]], [parts[:, 0].min()]
    for i in range(6):
        y0, delta = parts[:, i], parts[:, i+1]-parts[:, i]
        fractions = [1.]
        for a, b in combinations(range(3), 2):
            slope = delta[a]-delta[b]
            if abs(slope) > 1e-15:
                fraction = (y0[b]-y0[a])/slope
                if EPS < fraction < 1-EPS:
                    fractions.append(float(fraction))
        for f in sorted(set(fractions)):
            xx.append(x[i]+f*(x[i+1]-x[i]))
            yy.append((y0+f*delta).min())
    return np.array(xx), np.array(yy)


def first_range(parts, threshold, rule='mean', coordinate='distance',
                bracket_basis='observed_distance_means'):
    """Exact connected pass range for component piecewise-linear interpolants.

    Threshold equality passes, including the right edge of a plateau. A near
    failure has NaN radius, while clipped_bound_m=4 only enables order checks.
    For right censoring radius=256 is explicitly a support-bound lower bound.
    Neither endpoint flag manufactures an out-of-window crossing.
    """
    if not np.isfinite(threshold):
        raise ValueError('threshold must be finite')
    x, y = _aggregate_knots(parts, rule, coordinate)
    to_distance = (lambda v: float(v)) if coordinate == 'distance' else (lambda v: float(2.**v))
    bad = np.flatnonzero(y < threshold-EPS)
    eq = np.isclose(y, threshold, atol=EPS, rtol=0)
    adjacent = np.flatnonzero(eq[:-1] & eq[1:])
    plateaus = []
    if len(adjacent):
        for run in np.split(adjacent, np.flatnonzero(np.diff(adjacent)>1)+1):
            plateaus.append([to_distance(x[run[0]]), to_distance(x[run[-1]+1])])
    if len(bad) and bad[0] == 0:
        status, radius, clipped = 'below_near', np.nan, 4.
    elif not len(bad):
        status, radius, clipped = 'right_censored', 256., 256.
    else:
        i = int(bad[0])
        root = x[i-1]+(threshold-y[i-1])*(x[i]-x[i-1])/(y[i]-y[i-1])
        radius = to_distance(root)
        status, clipped = 'crossing', radius
    nodes = (parts.mean(axis=0) if rule == 'mean' else
             parts.min(axis=0) if rule == 'all' else parts[METRICS.index(rule)])
    node_bad = np.flatnonzero(nodes < threshold-EPS)
    j = int(node_bad[0]) if len(node_bad) else 7
    left = np.nan if j == 0 else float(DISTANCES[j-1])
    right = np.nan if j == 7 else float(DISTANCES[j])
    return dict(radius_m=radius, status=status, clipped_bound_m=clipped,
                support_min_m=4., support_max_m=256.,
                left_passing_node_m=left, right_failing_node_m=right,
                bracket_basis=bracket_basis,
                plateau_intervals=json.dumps(plateaus, separators=(',', ':')),
                later_passing_nodes=int((nodes[j+1:] >= threshold-EPS).sum()) if j < 7 else 0)


def completion_bounds(raw, thresholds=THRESHOLDS):
    """Formal missing-completion outer bounds scoped to IR_LOG, not M4/SIG.

    Completion extremes need not be jointly physically realizable when the
    correlations share recordings. They remain conservative outer constraints.
    If a missing slot has no definable potential correlation, reinterpret this
    entire result as a stress test. Counts here are slots, not sample precision.
    """
    summary = summary_cells(raw)
    return _completion_endpoints(summary['mean'], summary['completion_low'],
        summary['completion_high'], thresholds,
        'every_missing_slot_has_a_defined_correlation_in_[-1,1]')


def _completion_endpoints(mean, lower, upper, thresholds, assumption):
    fitted = {label: pava_nodes(values) for label, values in
              [('lower',lower), ('point',mean), ('upper',upper)]}
    if ((fitted['lower']-fitted['point']) > EPS).any() or ((fitted['point']-fitted['upper']) > EPS).any():
        raise AssertionError('Order-preserving PAVA completion check failed')
    rows = []
    for k, call in enumerate(CALLS):
        for rule in ('mean', 'all'):
            for threshold in thresholds:
                row = dict(model_id='IR_LOG', call=call, rule=rule, threshold=float(threshold),
                           support_min_m=4., support_max_m=256.,
                           scope='completed_data_IR_LOG_outer_bound_not_sampling_interval',
                           assumption=assumption)
                for label in ('lower','point','upper'):
                    r = first_range(fitted[label][k], threshold, rule, 'log2',
                                    'IR_LOG_fitted_nodes_not_raw_measurements')
                    for key in ('radius_m','status','clipped_bound_m','left_passing_node_m',
                                'right_failing_node_m','plateau_intervals'):
                        row[f'{label}_{key}'] = r[key]
                if not (row['lower_clipped_bound_m'] <= row['point_clipped_bound_m']+1e-9 <=
                        row['upper_clipped_bound_m']+2e-9):
                    raise AssertionError('Completion endpoint order failed')
                rows.append(row)
    return pd.DataFrame(rows)


def missing_sensitivity(raw, legal_bounds, thresholds=THRESHOLDS):
    """Sensitivity to bounded differences in *cell means*, and direct node evidence.

    Delta bounds the difference between the missing-slot mean and the observed
    mean of each cell. These are nested assumptions, with either sign allowed.
    The legal box is reported separately. Pairwise separation certifies an
    order within the stated box; overlap leaves the order unresolved by the box.
    """
    summary = summary_cells(raw)
    mean = summary['mean']
    fraction_missing = summary['missing']/300
    conditional = []
    for delta in (0., .01, .02, .05, .10, .20):
        lower = mean - fraction_missing * np.minimum(delta, mean+1)
        upper = mean + fraction_missing * np.minimum(delta, 1-mean)
        bounds = _completion_endpoints(mean,lower,upper,thresholds,
            'abs(missing_cell_mean-observed_cell_mean)<=delta, clipped to [-1,1]')
        conditional.append(bounds.assign(delta=delta))
    conditional = pd.concat(conditional,ignore_index=True)

    ranks = []
    cases = [('legal_box',None,legal_bounds)]
    cases.extend(('bounded_cell_mean',delta,group) for delta,group in conditional.groupby('delta'))
    for case,delta,frame in cases:
        for (rule,threshold),rows in frame.groupby(['rule','threshold']):
            keyed = rows.set_index('call')
            for first,second in combinations(CALLS,2):
                a,b = keyed.loc[first],keyed.loc[second]
                margin_ab = a.lower_clipped_bound_m-b.upper_clipped_bound_m
                margin_ba = b.lower_clipped_bound_m-a.upper_clipped_bound_m
                winner = first if margin_ab > EPS else second if margin_ba > EPS else ''
                ranks.append(dict(model_id='IR_LOG',case=case,delta=delta,rule=rule,
                    threshold=threshold,call_a=first,call_b=second,guaranteed_longer=winner,
                    a_lower_minus_b_upper_m=margin_ab,b_lower_minus_a_upper_m=margin_ba,
                    comparison='in-window clipped endpoints with boundary statuses in source bounds'))

    nodes = []
    lower,upper = summary['completion_low'],summary['completion_high']
    for rule in (*METRICS,'mean','all'):
        if rule in METRICS:
            j = METRICS.index(rule)
            point,lo,hi = mean[:,j],lower[:,j],upper[:,j]
        elif rule=='mean':
            point,lo,hi = mean.mean(axis=1),lower.mean(axis=1),upper.mean(axis=1)
        else:
            point,lo,hi = mean.min(axis=1),lower.min(axis=1),upper.min(axis=1)
        for j,distance in enumerate(DISTANCES):
            for k,call in enumerate(CALLS):
                higher = [other for i,other in enumerate(CALLS) if lo[k,j]>hi[i,j]+EPS]
                for threshold in thresholds:
                    status = ('always_pass' if lo[k,j]>=threshold else
                        'always_below' if hi[k,j]<threshold else 'undetermined')
                    nodes.append(dict(call=call,rule=rule,distance_m=distance,threshold=threshold,
                        observed=point[k,j],completion_low=lo[k,j],completion_high=hi[k,j],
                        status=status,always_above_calls='|'.join(higher),
                        scope='measured_distance_only_legal_completion_box'))
    return {'completion_conditional_bounds':conditional,
            'completion_rank_guarantees':pd.DataFrame(ranks),
            'observed_node_guarantees':pd.DataFrame(nodes)}


def row_order_diagnostic(raw, thresholds=THRESHOLDS, seed=20261126):
    """Reproduce 27 ordered draws of *arbitrary* blocks as a falsification demo.

    This is explicitly the rejected estimator from the older implementation.
    Quantiles use its boundary-clipped convention for an exact comparison and
    are labelled legacy_clipped. Near-fail and right-censor counts are retained.
    The same permutation is used across files to demonstrate row-order
    dependence; doing so is not a claim that cross-file rows are true pairs.
    """
    raw = _validate(raw)
    pooled = summary_cells(raw)['mean']
    draws = list(product(range(3), repeat=3))
    orders = [('original', np.arange(300)),
              ('shift_50', np.roll(np.arange(300), 50)),
              ('shared_permutation', np.random.default_rng(seed).permutation(300))]
    rows = []
    for label, order in orders:
        permuted = raw[:, :, order, :]
        permuted_mean = summary_cells(permuted)['mean']
        if not np.array_equal(permuted_mean, pooled):
            raise AssertionError('Anonymous cell means changed under row permutation')
        groups = permuted.reshape(3, 3, 3, 100, 7)
        valid = np.isfinite(groups).sum(axis=3)
        if (valid == 0).any():
            raise ValueError('Arbitrary legacy block has no observations; rejected diagnostic undefined')
        block_means = np.nansum(groups, axis=3)/valid
        sampled = [np.take(block_means, draw, axis=2).mean(axis=2) for draw in draws]
        estimands = [block_means.mean(axis=2), *sampled]
        nodes = [pava_nodes(a) for a in estimands]
        for k, call in enumerate(CALLS):
            for threshold in thresholds:
                estimates = [first_range(a[k], threshold, 'mean', 'log2',
                                         'arbitrary_block_PAVA_nodes_not_real_source_groups') for a in nodes]
                values = np.array([e['clipped_bound_m'] for e in estimates[1:]])
                qlow, qhigh = np.quantile(values, [.025,.975])
                rows.append(dict(partition=label, call=call, rule='mean', threshold=float(threshold),
                    anonymous_cell_mean_unchanged=True,
                    arbitrary_block_point_m=estimates[0]['radius_m'], point_status=estimates[0]['status'],
                    legacy_clipped_q025_m=float(qlow), legacy_clipped_q975_m=float(qhigh),
                    ordered_draws=len(draws), draws_below_near=sum(e['status']=='below_near' for e in estimates[1:]),
                    draws_right_censored=sum(e['status']=='right_censored' for e in estimates[1:]),
                    seed=seed, interpretation='counterexample_only_no_inferential_coverage'))
    return pd.DataFrame(rows)


def raw_rebound_diagnostics(raw, thresholds=THRESHOLDS):
    """Observed summaries, original reversals and first interpolated failures.

    Observed-node brackets are explicitly distinct from IR_LOG fitted-node
    brackets in completion_bounds. An interpolated first crossing is not an
    observed threshold distance, and no assertion is made about unseen dips.
    """
    s = summary_cells(raw)
    means = s['mean']
    nodes, rebounds, crossings = [], [], []
    for k, call in enumerate(CALLS):
        for j, metric in enumerate(METRICS):
            for i, distance in enumerate(DISTANCES):
                nodes.append(dict(call=call, metric=metric, distance_m=distance,
                    n_pairs=int(s['n_valid'][k,j,i]), missing=int(s['missing'][k,j,i]),
                    observed_mean=means[k,j,i], completion_low=s['completion_low'][k,j,i],
                    completion_high=s['completion_high'][k,j,i], node_kind='observed_distance_mean'))
        for rule in (*METRICS, 'mean', 'all'):
            series = (means[k].mean(axis=0) if rule == 'mean' else
                      means[k].min(axis=0) if rule == 'all' else means[k,METRICS.index(rule)])
            for i in np.flatnonzero(np.diff(series)>EPS):
                rebounds.append(dict(call=call, rule=rule, left_distance_m=DISTANCES[i],
                    right_distance_m=DISTANCES[i+1], left_observed=series[i],
                    right_observed=series[i+1], increase=series[i+1]-series[i]))
            for threshold in thresholds:
                signs = series >= threshold-EPS
                r = first_range(means[k], threshold, rule, 'distance', 'observed_distance_means')
                crossings.append(dict(model_id='RAW_LINEAR', call=call, rule=rule,
                    threshold=float(threshold), n_observed_downcrossings=int((signs[:-1]&~signs[1:]).sum()),
                    n_observed_upcrossings=int((~signs[:-1]&signs[1:]).sum()), **r))
    return dict(raw_nodes=pd.DataFrame(nodes), raw_rebounds=pd.DataFrame(rebounds),
                raw_first_crossings=pd.DataFrame(crossings))
