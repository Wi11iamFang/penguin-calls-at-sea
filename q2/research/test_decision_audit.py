"""Boundary, inverse-rule, and saved-model replay tests for decision scenarios."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from .decision_audit import (
    ROOT, RULES, FrozenQ3, PassRange, compare_functions, continuous_range,
    envelope_requirement, exponential_roots, intersect_ranges, rank_calls,
    replay_export, score, summarize_rules, support_table,
)
from .functional import read_inputs


class EnvelopeTests(unittest.TestCase):
    def test_known_arithmetic_geometric_and_softmin_inverses(self):
        cases = {"mean_equal": .1, "geometric_equal": .7**3,
                 "softmin_equal": (3/.7**2-2)**-.5}
        for candidate, expected in cases.items():
            with self.subTest(candidate=candidate):
                result = envelope_requirement(1., 1., .7, candidate)
                self.assertEqual(result["status"], "reachable")
                self.assertAlmostEqual(result["required_envelope"], expected, places=11)

    def test_zero_sufficient_unreachable_and_boundary_equality(self):
        self.assertEqual(envelope_requirement(1., 1., .5, "mean_equal")["status"], "zero_sufficient")
        unreachable = envelope_requirement(.6, .8, .7, "hard_min")
        self.assertEqual(unreachable["status"], "unreachable")
        self.assertTrue(np.isnan(unreachable["required_envelope"]))
        exact = envelope_requirement(.5, .5, 2/3, "mean_equal")
        self.assertEqual(exact["required_envelope"], 1.)
        self.assertEqual(exact["status"], "reachable")
        plateau = envelope_requirement(.7, .8, .7, "hard_min")
        self.assertEqual(plateau["required_envelope"], .7)
        self.assertEqual(plateau["status"], "reachable")
        for candidate in RULES:
            self.assertEqual(envelope_requirement(.5, .5, 0., candidate)["required_envelope"], 0.)

    def test_all_rules_roundtrip_without_turning_weights_into_minimum_weights(self):
        for candidate in RULES:
            threshold = float(score([.8, .75, .6], candidate))
            result = envelope_requirement(.8, .75, threshold, candidate)
            self.assertAlmostEqual(result["required_envelope"], .6, places=10)
            e = result["required_envelope"]
            self.assertGreaterEqual(float(score([.8, .75, e+1e-8], candidate)), threshold)
            self.assertLess(float(score([.8, .75, e-1e-8], candidate)), threshold)
        with self.assertRaises(ValueError):
            envelope_requirement(0., .7, .6, "mean_equal")


class ContinuousBoundaryTests(unittest.TestCase):
    def test_exponential_polynomial_all_roots_including_narrow_dip(self):
        original = [1., 1.00001, 2.]
        coefficients = np.poly(original)[::-1]
        actual = exponential_roots(coefficients, np.arange(4), -.1, 1.)
        np.testing.assert_allclose(actual, np.log(original), atol=2e-9, rtol=0)

    def test_tangency_is_not_an_interval_of_failure(self):
        roots = exponential_roots([1., -2., 1.], [0., 1., 2.], -1., 1.)
        np.testing.assert_allclose(roots, [0.], atol=1e-12)
        result = continuous_range(lambda x: x*x, 0., -1., 1., roots)
        self.assertEqual(result.status, "right_censored")
        self.assertEqual(result.intervals, [[-1., 1.]])

    def test_reentry_does_not_restore_initial_range(self):
        result = continuous_range(lambda d: (d-1)*(d-2), 0., 0., 3., [1., 2.])
        self.assertEqual(result.status, "crossing")
        self.assertEqual(result.radius_m, 1.)
        self.assertEqual(result.later_intervals, [[2., 3.]])
        failed = continuous_range(lambda d: d, .5, 0., 1., [.5])
        self.assertEqual(failed.status, "below_near")
        self.assertTrue(np.isnan(failed.radius_m))
        self.assertEqual(failed.later_intervals, [[.5, 1.]])

    def test_equality_at_near_endpoint_and_joint_limiter(self):
        a = continuous_range(lambda d: 1.-d, .5, .5, 1., [.5])
        self.assertEqual((a.status, a.radius_m), ("crossing", .5))
        b = PassRange("crossing", .8, [[.5, .8]])
        joint, limiter = intersect_ranges(a, b, .5, 1.)
        self.assertEqual((joint.status, joint.radius_m, limiter), ("crossing", .5, "acoustic"))
        failed = PassRange("below_near", np.nan, [[.7, 1.]])
        joint, limiter = intersect_ranges(a, failed, .5, 1.)
        self.assertEqual(limiter, "behavior_below_near")
        self.assertTrue(np.isnan(joint.radius_m))


class FrozenBehaviorTests(unittest.TestCase):
    def test_current_frozen_model_replays_every_exported_state_and_marginal(self):
        model = FrozenQ3(ROOT/"results/q3/joint_model.json")
        exported = pd.read_csv(ROOT/"results/q3/q4_conditional_probabilities.csv")
        check = replay_export(model, exported)
        self.assertTrue(check["passed"])
        self.assertEqual(check["rows"], len(exported))

    def test_frozen_threshold_roots_for_known_logistic_probability(self):
        record = json.loads((ROOT/"results/q3/joint_model.json").read_text(encoding="utf-8"))
        theta = np.zeros(30)
        theta[1] = .4  # Vocal intercept; no pair interactions gives independent behaviours.
        theta[6*3+1] = -1.
        record["theta"] = theta.tolist()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"model.json"
            path.write_text(json.dumps(record), encoding="utf-8")
            model = FrozenQ3(path)
            roots = model.threshold_roots("flat", "commuting", "contact", .5, 4., 256.)
            np.testing.assert_allclose(roots, [50.*np.exp(.4)], atol=1e-8, rtol=0)
            result = continuous_range(lambda d: model.probability("flat", "commuting", d, "contact"),
                                      .5, 4., 256., roots)
            self.assertEqual(result.status, "crossing")

    def test_group_unsupported_and_stratum_specific_near_distance(self):
        data = read_inputs(ROOT/"q2/research/data/behavior_inputs.csv")
        table = support_table(data).set_index(["CallType", "Context"])
        self.assertEqual(table.loc[("mod", "searching"), "support_status"], "group_unsupported")
        self.assertEqual(table.loc[("flat", "searching"), "support_min_m"], 50.)
        self.assertFalse(table.joint_covariate_support_guaranteed.any())


class DecisionSummaryTests(unittest.TestCase):
    @staticmethod
    def records():
        return pd.DataFrame([dict(CallType=call, Context="commuting", goal=goal, tau=.5, q=.25,
            candidate=candidate, support_min_m=4., support_max_m=200.,
            joint_status="crossing", joint_radius_m=radius, limiter="behavior")
            for candidate in RULES for call, radius in (("flat", 40.), ("mod", 60.), ("tv", 80.))
            for goal in ("contact", "recruitment")])

    def test_strict_order_requires_all_rules_and_common_finite_support(self):
        table = self.records()
        rankings = rank_calls(table)
        self.assertTrue(rankings.conclusion.eq("strict_rule_invariant_order").all())
        self.assertTrue(rankings.order.eq("tv>mod>flat").all())
        table.loc[(table.CallType == "tv") & (table.candidate == "hard_min"), "joint_status"] = "right_censored"
        self.assertTrue(rank_calls(table).conclusion.eq("undetermined_boundary_or_support").all())
        table = self.records()
        table.loc[table.CallType == "flat", "support_max_m"] = 50.
        self.assertTrue(rank_calls(table).conclusion.eq("undetermined_boundary_or_support").all())

    def test_common_behavior_limit_and_no_fabricated_function_order(self):
        table = self.records()
        summary = summarize_rules(table)
        self.assertTrue(summary.common_behavior_limit.all())
        self.assertTrue(summary.stop_acoustic_optimization.all())
        self.assertTrue(compare_functions(table).conclusion.eq("equal").all())
        table.loc[table.goal == "recruitment", "joint_status"] = "below_near"
        self.assertTrue(compare_functions(table).conclusion.eq("undetermined_or_rule_dependent").all())


if __name__ == "__main__":
    unittest.main()
