"""Fixed-distance signal-loss scenarios for the selected Q3 distribution."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

from q3.conditional_boundary import _contact_terms
from q3.conditional_followup_fit import apply_tilt
from q3.conditional_gate_deploy import load_model
from q3.conditional_gate_fit import apply_gate
from q3.conditional_rebuild import rebuild
from q3.joint import FEATURES, PAIRS, STATES, design
from .source import DEFAULT_ARTIFACT, source_identity


GOALS = {"contact": 1, "recruitment": 2}


def check_loss(signal_loss):
    if (isinstance(signal_loss, (bool, np.bool_)) or not np.isscalar(signal_loss)
            or not np.isfinite(signal_loss) or not 0 <= signal_loss <= .2):
        raise ValueError("signal_loss must be a finite fraction between 0 and 0.2.")
    return float(signal_loss)


class SignalScenario:
    """Change raw M7 fidelity and retain both selected A=0 calibration layers."""

    def __init__(self, artifact_path=DEFAULT_ARTIFACT):
        self.artifact_path = Path(artifact_path)
        self.source_identity = source_identity() if self.artifact_path.resolve() == DEFAULT_ARTIFACT else None
        self.base = load_model(self.artifact_path)
        self.curves = self.base.curves
        donor = self.base.donor.model
        index = donor.features["approach"].index("frozen_M7_equal_mean")
        self.fidelity_coefficient = float(donor.coefficients[2][index] / donor.scalers[2][1][index])

    def fidelity(self, frame, signal_loss=0):
        loss = check_loss(signal_loss)
        return (1-loss) * self.curves.evaluate(frame).mean(axis=1)

    def predict(self, frame, signal_loss=0):
        loss = check_loss(signal_loss)
        if loss == 0:
            return self.base.predict(frame)
        old = self.base.old.predict(frame)
        natural = frame.CallType.ne("control").to_numpy()
        if not natural.any():
            return old
        fidelity = self.curves.evaluate(frame).mean(axis=1)
        logits = self.base.donor.model.logits(frame)
        adjustment = -loss * fidelity * self.fidelity_coefficient
        donor = softmax(logits + adjustment[:, None] * STATES[:, 2], axis=1)
        combined = rebuild(old, donor, natural)
        tilted = apply_tilt(combined, natural, self.base.no_approach_log_odds_shift)
        return apply_gate(tilted, natural, frame.Context.eq("searching").to_numpy(),
                          self.base.beta, self.base.searching_center)

    def probability(self, call, context, distance, goal, signal_loss=0,
                    Npenguins=8, VocalNcallsBefore=0):
        if goal not in GOALS:
            raise ValueError(f"Unknown functional goal: {goal}")
        frame = pd.DataFrame(dict(CallType=call, Context=context,
                                  Distance=np.atleast_1d(distance).astype(float),
                                  Npenguins=Npenguins, VocalNcallsBefore=VocalNcallsBefore))
        p = self.predict(frame, signal_loss) @ STATES[:, GOALS[goal]]
        return float(p[0]) if np.ndim(distance) == 0 else p

    def distance_terms(self, call, context, signal_loss=0,
                       Npenguins=8, VocalNcallsBefore=0):
        """Expanded positive denominator with masks for both functional marginals."""
        loss = check_loss(signal_loss)
        if Npenguins != 8 or VocalNcallsBefore != 0:
            raise ValueError("Continuous scenarios currently require Npenguins=8 and baseline=0.")
        if call == "control":
            frame = pd.DataFrame([dict(CallType=call, Context=context, Distance=50.,
                                       Npenguins=8, VocalNcallsBefore=0)])
            # The original control law has no conditional-composition tilt.
            self.base.old.predict(frame)  # Validate categorical and numeric inputs.
            old = self.base.old
            a = (design(frame) @ old.beta @ STATES.T + PAIRS @ old.theta[-3:])[0]
            b = old.beta[FEATURES.index("log_distance_50")] @ STATES.T
            return a, b, np.zeros(8), STATES[:, 1], STATES[:, 2]
        a, b, g, vocal = _contact_terms(
            *self.base._old_distance_terms(call, context),
            *self.base.donor.model.distance_terms(call, context),
        )
        # _contact_terms enumerates A=0 and A=1 groups in that order.
        approach = np.repeat([0., 1.], len(a)//2)
        return a, b, (1-loss)*g, vocal, approach
