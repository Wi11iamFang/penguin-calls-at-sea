"""Shared first-onset clocks and explicit time-budget scenarios for Q4.

An event means at least one group member starts the behavior within 60 seconds.
The joint thinning operator assumes conditional independence of onset times given
the recorded 60-second H/V/A state. The functional union bounds relax that timing
dependence while retaining the same terminal eight-state distribution.
"""
from __future__ import annotations

import numpy as np

from q3.acoustic_outputs import observed_endpoints
from q3.joint import STATES

HORIZON_SECONDS = 60.0
BEHAVIORS = ("heads", "vocal", "approach")
PROBABILITY_TOLERANCE = 2e-12
SHORE_LOSS_REFERENCE = 0.549095073846
SHORE_REFERENCE_SECONDS = HORIZON_SECONDS * (1 - SHORE_LOSS_REFERENCE)
SHORE_REFERENCE_DOI = "10.1016/j.scitotenv.2026.182372"
SHORE_REFERENCE_SCOPE = (
    "External reference from an onshore vigilance budget. "
    "A sea response-time transfer is an explicit scenario assumption."
)
TIMING_ASSUMPTION = "independent_onset_given_60_second_HVA_state"
PARTICIPATION_ASSUMPTION = (
    "Given at least one participating bird, the average participation of each "
    "remaining group member is xi."
)


def _scalar_or_array(value):
    values = np.asarray(value)
    return float(values) if values.ndim == 0 else values


def _probabilities(value, name):
    values = np.asarray(value, dtype=float)
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError(f"{name} must contain finite probabilities in [0, 1].")
    return values


def _joint_probabilities(value):
    values = _probabilities(value, "Eight-state probabilities")
    if values.ndim not in (1, 2) or values.shape[-1] != 8:
        raise ValueError("Expected one eight-state distribution or a row matrix.")
    if not np.allclose(values.sum(axis=-1), 1.0, rtol=0, atol=PROBABILITY_TOLERANCE):
        raise ValueError("Each eight-state distribution must sum to one.")
    return values


class EmpiricalClock:
    """Right-continuous CDF of exact onset times among the observed responders."""

    def __init__(self, times):
        values = np.asarray(times, dtype=float)
        if values.ndim != 1 or not len(values):
            raise ValueError("A clock needs at least one observed event time.")
        if not np.isfinite(values).all() or ((values < 0) | (values > HORIZON_SECONDS)).any():
            raise ValueError("Observed event times must be finite and within [0, 60].")
        self.times = np.sort(values.copy())
        self.times.setflags(write=False)
        self.n_events = len(values)
        self.n_zero = int(np.count_nonzero(values == 0))
        self.support = np.unique(np.r_[0.0, self.times, HORIZON_SECONDS])
        self.support.setflags(write=False)

    def cdf(self, time):
        values = np.asarray(time, dtype=float)
        if not np.isfinite(values).all() or ((values < 0) | (values > HORIZON_SECONDS)).any():
            raise ValueError("Time must be finite and within the observed 0–60 second window.")
        probability = np.searchsorted(self.times, values, side="right") / self.n_events
        return _scalar_or_array(probability)


def clocks_from_events(data):
    """Use the audited Q3 flags, preserving the 68/85/23 official event counts."""
    outcomes = observed_endpoints(data)
    clocks = {}
    for behavior in BEHAVIORS:
        flags, times = outcomes[behavior]
        selected = np.asarray(times, dtype=float)[np.asarray(flags, dtype=bool)]
        clocks[behavior] = EmpiricalClock(selected)
    return clocks


def retentions_at(clocks, time):
    if np.ndim(time) != 0:
        raise ValueError("Use one scenario time for the joint transition.")
    if set(clocks) != set(BEHAVIORS):
        raise ValueError("Expected exactly the heads, vocal and approach clocks.")
    retention = np.array([clocks[behavior].cdf(time) for behavior in BEHAVIORS])
    return _probabilities(retention, "Onset retention")


def time_transition(retention):
    """Rows are 60-second states and columns are states already started by time t."""
    retention = _probabilities(retention, "Onset retention")
    if retention.shape != (3,):
        raise ValueError("Expected one retention for each H/V/A behavior.")
    transition = np.ones((8, 8))
    for behavior in range(3):
        eventual = STATES[:, behavior, None]
        started = STATES[None, :, behavior]
        factor = np.where(
            eventual == 0,
            (started == 0).astype(float),
            np.where(started == 1, retention[behavior], 1 - retention[behavior]),
        )
        transition *= factor
    if not np.allclose(transition.sum(axis=1), 1.0, rtol=0, atol=PROBABILITY_TOLERANCE):
        raise ArithmeticError("Invalid conditional onset transition.")
    return transition


def thin_joint(p60, clocks, time):
    """Construct all eight finite-time cells using the declared onset assumption."""
    probabilities = _joint_probabilities(p60)
    retention = retentions_at(clocks, time)
    if float(time) == HORIZON_SECONDS:
        # Exact recovery also preserves the original floating-point byte values.
        return probabilities.copy()
    transformed = probabilities @ time_transition(retention)
    _joint_probabilities(transformed)
    return transformed


def functional_union_bounds(p60, clocks, time):
    """V/A union bounds conditional on terminal cells and the shared marginal clocks."""
    probabilities = _joint_probabilities(p60)
    retention = retentions_at(clocks, time)
    vocal = STATES[:, 1] * retention[1]
    approach = STATES[:, 2] * retention[2]
    lower = probabilities @ np.maximum(vocal, approach)
    upper = probabilities @ np.minimum(1.0, vocal + approach)
    independent = probabilities @ (vocal + approach - vocal * approach)
    return {
        "lower": _scalar_or_array(lower),
        "independent": _scalar_or_array(independent),
        "upper": _scalar_or_array(upper),
        "assumption": TIMING_ASSUMPTION,
        "bound_scope": "Frechet bounds within each terminal cell, with the given shared marginal clocks.",
    }


def critical_time(delta, clock, threshold=0.05, signal_pass=True):
    """Earliest exact clock support sustaining a signed excess-response target.

    A signal gate that already fails has priority. A negative excess cannot
    sustain a nonnegative target at 60 seconds. In that case the time budget is
    marked insufficient even when an empty zero-second CDF would equal zero.
    """
    if np.ndim(delta) != 0 or np.ndim(threshold) != 0:
        raise ValueError("Use scalar excess and threshold for critical time.")
    values = np.asarray([delta, threshold], dtype=float)
    if not np.isfinite(values).all() or not -1 <= delta <= 1 or not 0 <= threshold <= 1:
        raise ValueError("Require signed excess in [-1, 1] and threshold in [0, 1].")
    if not isinstance(signal_pass, (bool, np.bool_)):
        raise ValueError("signal_pass must be a boolean.")
    result = {
        "status": "signal_failure",
        "delta_at_60": float(delta),
        "required_excess": float(threshold),
        "retention_required": float("nan"),
        "required_time_s": float("nan"),
        "tolerable_time_loss_s": float("nan"),
        "excess_at_required_time": float("nan"),
    }
    if not signal_pass:
        return result
    if delta * clock.cdf(HORIZON_SECONDS) < threshold - PROBABILITY_TOLERANCE:
        result["status"] = "insufficient_at_60"
        return result
    if delta <= 0:
        # The zero target and a zero excess, within the equality tolerance.
        result.update(status="at_zero", retention_required=0.0, required_time_s=0.0,
                      tolerable_time_loss_s=HORIZON_SECONDS, excess_at_required_time=0.0)
        return result
    required = np.clip(threshold / delta, 0.0, 1.0)
    pass_mask = delta * np.asarray(clock.cdf(clock.support)) >= threshold - PROBABILITY_TOLERANCE
    if not pass_mask.any():
        raise ArithmeticError("Full-window feasibility has no corresponding onset time.")
    earliest = float(clock.support[np.flatnonzero(pass_mask)[0]])
    result.update(
        status="at_zero" if earliest == 0 else "sufficient",
        retention_required=float(required),
        required_time_s=earliest,
        tolerable_time_loss_s=HORIZON_SECONDS - earliest,
        excess_at_required_time=float(delta * clock.cdf(earliest)),
    )
    return result


def control_time_bounds(p_natural, p_control, clock, time):
    """Signed response excess when the control onset retention is unidentified.

    At 60 seconds the conditional clock endpoint is one even for an
    unidentified control clock, so the bounds coincide with the excess P60.
    """
    natural = _probabilities(p_natural, "Natural-response probability")
    control = _probabilities(p_control, "Control-response probability")
    natural, control = np.broadcast_arrays(natural, control)
    if np.ndim(time) != 0:
        raise ValueError("Use one time for the control-clock scenario.")
    retained = natural * clock.cdf(time)
    lower = retained - control
    upper = lower if float(time) == HORIZON_SECONDS else retained
    return {"lower": _scalar_or_array(lower), "upper": _scalar_or_array(upper)}


def expected_responders(probability, group_size, xi=0.5):
    """Bounds and an explicit conditional-participation scenario for a group."""
    p = _probabilities(probability, "At-least-one participation probability")
    n = np.asarray(group_size, dtype=float)
    if not np.isfinite(n).all() or (n < 1).any() or (n != np.floor(n)).any():
        raise ValueError("Group size must be a positive integer.")
    participation = _probabilities(xi, "Conditional participation xi")
    p, n, participation = np.broadcast_arrays(p, n, participation)
    return {
        "lower": _scalar_or_array(p),
        "expected": _scalar_or_array(p * (1 + (n - 1) * participation)),
        "upper": _scalar_or_array(p * n),
        "xi": _scalar_or_array(participation),
        "assumption": PARTICIPATION_ASSUMPTION,
    }


class _MixtureMarginalClock:
    """Marginal onset as a function of wall-clock horizon under video budgets."""

    def __init__(self, mixture, behavior):
        if behavior not in BEHAVIORS:
            raise ValueError("Unknown behavior for a mixture clock.")
        self.mixture = mixture
        self.behavior = behavior
        usable = (mixture.fractions > 0) & (mixture.weights > 0)
        events = mixture.clocks[behavior].support[:, None]
        fraction = mixture.fractions[usable]
        candidates = events / fraction
        candidates = np.where(candidates * fraction < events,
                              np.nextafter(candidates, np.inf), candidates)
        self.support = np.unique(np.r_[0.0, candidates[candidates <= HORIZON_SECONDS],
                                       HORIZON_SECONDS])
        self.support.setflags(write=False)

    def cdf(self, horizon):
        values = self.mixture.clocks[self.behavior].cdf(self.mixture.effective_times(horizon))
        return _scalar_or_array(np.clip(np.asarray(values) @ self.mixture.weights, 0, 1))


class VideoClockMixture:
    """A mixture of full state transitions, one for each observed video budget.

    For horizon H, video v supplies T_v=H*(1-eta*loss_v). A common video budget
    affects all three onset clocks in a scenario. Marginal retention products
    therefore have to be averaged within video, before mixing those scenarios.
    """

    def __init__(self, clocks, losses, eta, weights=None):
        if set(clocks) != set(BEHAVIORS):
            raise ValueError("Expected exactly three observed onset clocks.")
        values = _probabilities(losses, "Video lost fractions")
        if values.ndim != 1 or not len(values):
            raise ValueError("Expected a nonempty vector of complete-video budgets.")
        if np.ndim(eta) != 0 or not np.isfinite(eta) or not 0 <= eta <= 1:
            raise ValueError("Shore-to-sea transfer eta must be a scalar in [0,1].")
        if weights is None:
            probabilities = np.full(len(values), 1 / len(values))
        else:
            probabilities = _probabilities(weights, "Video mixture weights")
            if probabilities.shape != values.shape or not np.isclose(
                    probabilities.sum(), 1, rtol=0, atol=PROBABILITY_TOLERANCE):
                raise ValueError("Video weights must match the budgets and sum to one.")
            probabilities = probabilities / probabilities.sum()
        self.clocks = dict(clocks)
        self.losses = values.copy()
        self.weights = probabilities.copy()
        self.eta = float(eta)
        self.fractions = 1 - self.eta * self.losses
        for array in (self.losses, self.weights, self.fractions):
            array.setflags(write=False)

    def effective_times(self, horizon=HORIZON_SECONDS):
        values = np.asarray(horizon, dtype=float)
        if not np.isfinite(values).all() or ((values < 0) | (values > HORIZON_SECONDS)).any():
            raise ValueError("The wall-clock horizon must be within [0,60].")
        times = values[..., None] * self.fractions
        # Products such as 50*(1-.8) may round one ulp below an exact CDF jump.
        # Compensate that product's downward rounding while preserving eta=0.
        adjusted = np.nextafter(times, np.inf)
        return np.where((times > 0) & (self.fractions < 1),
                        np.minimum(adjusted, HORIZON_SECONDS), times)

    def video_retentions(self, horizon=HORIZON_SECONDS):
        if np.ndim(horizon) != 0:
            raise ValueError("Use one wall-clock horizon for a state transition.")
        times = self.effective_times(horizon)
        return np.column_stack([self.clocks[name].cdf(times) for name in BEHAVIORS])

    def retentions(self, horizon=HORIZON_SECONDS):
        return np.clip(self.weights @ self.video_retentions(horizon), 0, 1)

    def at(self, horizon=HORIZON_SECONDS):
        """Return sum_v w_v K(T_v), with rows/columns in the usual HVA order."""
        retained = self.video_retentions(horizon)
        if np.all(retained == 1):
            return np.eye(8)
        transitions = np.array([time_transition(row) for row in retained])
        return np.clip(np.tensordot(self.weights, transitions, axes=(0, 0)), 0, 1)

    def apply(self, p60, horizon=HORIZON_SECONDS):
        probabilities = _joint_probabilities(p60)
        transition = self.at(horizon)
        if np.array_equal(transition, np.eye(8)):
            return probabilities.copy()
        output = probabilities @ transition
        _joint_probabilities(output)
        return output

    def clock(self, behavior):
        return _MixtureMarginalClock(self, behavior)

    def union_bounds(self, p60, horizon=HORIZON_SECONDS):
        """Average terminal-cell Frechet bounds within each video budget."""
        probabilities = _joint_probabilities(p60)
        retained = self.video_retentions(horizon)
        vocal = retained[:, 1, None] * STATES[None, :, 1]
        approach = retained[:, 2, None] * STATES[None, :, 2]
        lower = probabilities @ (self.weights @ np.maximum(vocal, approach))
        upper = probabilities @ (self.weights @ np.minimum(1.0, vocal + approach))
        independent = probabilities @ (self.weights @ (vocal + approach - vocal * approach))
        return {
            "lower": _scalar_or_array(np.clip(lower, 0, 1)),
            "independent": _scalar_or_array(np.clip(independent, 0, 1)),
            "upper": _scalar_or_array(np.clip(upper, 0, 1)),
            "assumption": "independent_onsets_given_terminal_state_and_video_budget",
            "bound_scope": "Video-weighted terminal-cell Frechet bounds for the given marginal clocks.",
        }

    def control_bounds(self, p_natural, p_control, behavior, horizon=HORIZON_SECONDS):
        """Excess bounds for a control clock unidentified on the common video budgets."""
        if np.ndim(horizon) != 0:
            raise ValueError("Use one wall-clock horizon for a control-clock scenario.")
        natural = _probabilities(p_natural, "Natural-response probability")
        control = _probabilities(p_control, "Control-response probability")
        natural, control = np.broadcast_arrays(natural, control)
        retained = natural * self.clock(behavior).cdf(horizon)
        # A 60-second effective window forces G_control=1 in that video.
        # Shorter windows permit all control events at zero or at sixty.
        known_complete_weight = float(self.weights @ (self.effective_times(horizon) == 60))
        return {
            "lower": _scalar_or_array(retained - control),
            "upper": _scalar_or_array(retained - control * known_complete_weight),
        }
