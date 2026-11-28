"""Check the continuous equation against the fitted eight-cell model."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
from scipy.special import softmax

from q2.research.functional import sha

from .conditional_boundary import (
    CURVES, DONOR_MODEL, OLD_MODEL, VERSION, _contact_terms, load_model,
)
from .joint import CALLS, CONTEXTS, STATES


class ConditionalBoundaryTests(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.path = Path(scratch.name) / "model.json"
        self.record = dict(version=VERSION, old_model_sha256=sha(OLD_MODEL),
                           donor_model_sha256=sha(DONOR_MODEL), frozen_m7_sha256=sha(CURVES),
                           no_approach_log_odds_shift=0.28)
        self.path.write_text(json.dumps(self.record), encoding="utf-8")

    def test_approach_and_control_are_preserved(self):
        model = load_model(self.path)
        frame = pd.DataFrame(dict(CallType=["flat", "mod", "tv", "control"],
                                  Context=["commuting", "searching", "after", "after"],
                                  Distance=[20., 50., 100., 100.], Npenguins=8.,
                                  VocalNcallsBefore=0.))
        old = model.old.predict(frame)
        donor = model.donor.predict(frame)
        deployed = model.predict(frame)
        np.testing.assert_array_equal(deployed[-1], old[-1])
        np.testing.assert_allclose(deployed[:3] @ STATES[:, 2], donor[:3] @ STATES[:, 2],
                                   atol=1e-14, rtol=0)
        # Conditional A=1 probabilities equal the original ones on each row.
        old_approach = old[:3, 1::2]
        new_approach = deployed[:3, 1::2]
        np.testing.assert_allclose(old_approach / old_approach.sum(axis=1, keepdims=True),
                                   new_approach / new_approach.sum(axis=1, keepdims=True),
                                   atol=1e-14, rtol=0)

    def test_expanded_contact_probability_and_bracket_roots(self):
        model = load_model(self.path)
        for call in CALLS[1:]:
            for context in CONTEXTS:
                with self.subTest(call=call, context=context):
                    distances = np.geomspace(4., 256., 9)
                    frame = pd.DataFrame(dict(CallType=call, Distance=distances))
                    cue = model.curves.evaluate(frame).mean(axis=1)
                    a, b, g, mask = _contact_terms(*model._old_distance_terms(call, context),
                                                   *model.donor.model.distance_terms(call, context))
                    logits = a + np.log(distances[:, None]/50.)*b + cue[:, None]*g
                    exact = model.probability(call, context, distances, "contact")
                    np.testing.assert_allclose(softmax(logits, axis=1) @ mask, exact,
                                               atol=1e-14, rtol=0)
                    if abs(exact[0] - exact[-1]) > 1e-5:
                        q = (exact[0] + exact[-1])/2.
                        roots = model.threshold_roots(call, context, "contact", q, 4., 256.)
                        self.assertTrue(roots)
                        np.testing.assert_allclose(model.probability(call, context, roots, "contact"),
                                                   q, atol=1e-10, rtol=0)

    def test_hash_and_version_mismatch_are_rejected(self):
        self.path.write_text(json.dumps(dict(self.record, old_model_sha256="unrelated")), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "hash changed"):
            load_model(self.path)
        self.path.write_text(json.dumps(dict(self.record, version="unknown")), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            load_model(self.path)


if __name__ == "__main__":
    unittest.main()
