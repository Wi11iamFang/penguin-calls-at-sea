"""Numerical edge cases for the Q3 acoustic decision interface."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

from q2.research.decision_audit import continuous_range
from .acoustic_boundary import acoustic_threshold_roots, load_q3


PARAMETERS = [(1., np.log(50.), 2.)]*3


class AcousticBoundaryTests(unittest.TestCase):
    @staticmethod
    def case(level, x_at_level, lower=55., upper=115.):
        # The accepted state's logit has a strict minimum near 74.6 m.
        at_minimum = expit(-.8)
        slope = 2.*at_minimum*(1.-at_minimum)
        a = level-slope*x_at_level-expit(-2.*x_at_level)

        def probability(distance):
            x = np.log(np.asarray(distance)/50.)
            return expit(a+slope*x+expit(-2.*x))

        roots = acoustic_threshold_roots([0., a], [0., slope], [0., 1.],
                                        [0, 1], .5, lower, upper, PARAMETERS)
        return probability, roots

    def test_hidden_narrow_dip_does_not_restore_near_range(self):
        fun, roots = self.case(-1e-8, .4)
        midpoint = 50.*np.exp(.4)
        expected = [brentq(lambda x: fun(x)-.5, 55., midpoint),
                    brentq(lambda x: fun(x)-.5, midpoint, 115.)]
        np.testing.assert_allclose(roots, expected, atol=5e-8, rtol=0)
        self.assertLess(roots[1]-roots[0], .1)
        passing = continuous_range(fun, .5, 55., 115., roots)
        self.assertEqual(passing.status, "crossing")
        self.assertAlmostEqual(passing.radius_m, roots[0])
        self.assertEqual(passing.later_intervals, [[roots[1], 115.]])

    def test_tangent_equality_keeps_range_connected(self):
        fun, roots = self.case(0., .4)
        np.testing.assert_allclose(roots, [50.*np.exp(.4)], atol=1e-8, rtol=0)
        passing = continuous_range(fun, .5, 55., 115., roots)
        self.assertEqual(passing.status, "right_censored")
        self.assertEqual(passing.intervals, [[55., 115.]])

    def test_two_extrema_and_three_threshold_crossings(self):
        curve = [(1., np.log(32.), 2.)]*3
        a = .35*np.log(50./32.)-.5
        fun = lambda d: expit(a+.35*np.log(d/50.)+expit(-2.*np.log(d/32.)))
        expected = [brentq(lambda d: fun(d)-.5, lo, hi)
                    for lo, hi in ((4., 25.), (30., 35.), (42., 256.))]
        roots = acoustic_threshold_roots([0., a], [0., .35], [0., 1.], [0, 1],
                                        .5, 4., 256., curve)
        np.testing.assert_allclose(roots, expected, atol=1e-8, rtol=0)
        passing = continuous_range(fun, .5, 4., 256., roots)
        self.assertEqual(passing.status, "below_near")
        self.assertEqual(passing.intervals, [[roots[0], roots[1]], [roots[2], 256.]])

    def test_equal_near_endpoint_only(self):
        lower, upper = 60., 70.
        fun, roots = self.case(0., np.log(lower/50.), lower, upper)
        passing = continuous_range(fun, .5, lower, upper, roots)
        self.assertEqual(passing.status, "crossing")
        self.assertEqual(passing.intervals, [[lower, lower]])

    def test_constant_probability_can_have_acoustic_logit(self):
        roots = acoustic_threshold_roots([0., 0., -1., -1.], [.2, .2, .4, .4],
                                        [0., 0., 1., 1.], [0, 1, 0, 1],
                                        .5, 4., 256., PARAMETERS)
        self.assertEqual(roots, [])
        result = continuous_range(lambda _: .5, .5, 4., 256., roots)
        self.assertEqual(result.status, "right_censored")

    def test_unsupported_version_method_and_m7_identity_raise(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"model.json"
            curves = SimpleNamespace(source_hash="expected")
            for record in ({"version": "unknown"},
                           {"version": "q3-acoustic-joint-v1", "method": "quadratic"},
                           {"version": "q3-acoustic-joint-v1", "method": "acoustic",
                            "frozen_m7_sha256": "other"}):
                path.write_text(json.dumps(record), encoding="utf-8")
                with self.subTest(record=record), self.assertRaises(ValueError):
                    load_q3(path, curves)


if __name__ == "__main__":
    unittest.main()
