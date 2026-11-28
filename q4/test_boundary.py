"""Regression checks for signal-only intervention and continuous net-response ranges."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, softmax

from q2.research import decision_audit as da
from q3.conditional_boundary import ROOT
from q3.conditional_rebuild import conditional_composition
from q3.joint import STATES
from .acoustic import DEFAULT_ARTIFACT, SignalScenario
from .boundary import boundary_table, matched_support, net_probability, net_threshold_roots, signed_roots
from .source import MODEL_VERSION, SOURCE, source_identity


PARAMETERS = [(1., np.log(50.), 2.)]*3


class SignalScenarioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = SignalScenario()
        cls.grid = pd.read_csv(SOURCE / "q4_conditional_probabilities.csv")

    def test_zero_scenario_replays_selected_eight_states(self):
        expected = self.grid[[f"p_{i:03b}" for i in range(8)]].to_numpy()
        p = self.model.predict(self.grid)
        np.testing.assert_allclose(p, expected, atol=2e-12, rtol=0)
        np.testing.assert_array_equal(p, self.model.base.predict(self.grid))
        self.assertTrue(self.grid.model_version.eq(MODEL_VERSION).all())
        identity = source_identity()
        self.assertEqual(identity["model_version"], MODEL_VERSION)
        self.assertEqual(identity["selected_variant"], "context_gate")

    def test_signal_changes_approach_total_and_preserves_tilted_conditionals(self):
        frame = self.grid.copy()
        snapshot = frame.copy(deep=True)
        base = self.model.predict(frame)
        p = self.model.predict(frame, .2)
        natural = frame.CallType.ne("control").to_numpy()
        np.testing.assert_array_equal(p[~natural], base[~natural])
        np.testing.assert_allclose(conditional_composition(p), conditional_composition(base), atol=2e-14, rtol=0)
        np.testing.assert_allclose(p.sum(axis=1), 1, atol=2e-14, rtol=0)
        self.assertTrue(((p[natural] @ STATES[:, 2]) <= base[natural] @ STATES[:, 2]).all())
        self.assertGreater(np.max(abs(p-base)), 1e-4)
        np.testing.assert_allclose(self.model.fidelity(frame, .2), .8*self.model.fidelity(frame), atol=1e-14)
        pd.testing.assert_frame_equal(frame, snapshot)

    def test_signal_predicts_arbitrary_group_size_and_baseline(self):
        frame = self.grid.iloc[[0, 1, 2, 3]].copy()
        frame.Npenguins = [2., 5., 12., 8.]
        frame.VocalNcallsBefore = [0., 1., 4., 2.]
        p = self.model.predict(frame, .05)
        self.assertEqual(p.shape, (4, 8))
        np.testing.assert_allclose(p.sum(axis=1), 1)
        with self.assertRaisesRegex(ValueError, "Npenguins=8"):
            self.model.distance_terms("flat", "commuting", .05, Npenguins=2)

    def test_expanded_terms_match_the_prediction(self):
        for call in ("control", "flat", "mod", "tv"):
            for context, loss in ((context, loss) for context in ("commuting", "searching", "after")
                                  for loss in (0., .1, .2)):
                d = np.geomspace(4., 256., 11)
                frame = pd.DataFrame(dict(CallType=call, Context=context, Distance=d,
                                          Npenguins=8, VocalNcallsBefore=0))
                a, b, g, v, approach = self.model.distance_terms(call, context, loss)
                fidelity = self.model.fidelity(frame)
                logits = a + np.log(d[:, None]/50)*b + fidelity[:, None]*g
                expanded = softmax(logits, axis=1)
                actual = self.model.predict(frame, loss) @ STATES
                np.testing.assert_allclose(expanded @ v, actual[:, 1], atol=2e-14, rtol=0)
                np.testing.assert_allclose(expanded @ approach, actual[:, 2], atol=2e-14, rtol=0)

    def test_new_gate_has_effect_on_contact_but_preserves_approach(self):
        from q3.conditional_boundary import load_model as load_followup
        from q3.conditional_gate_deploy import BASELINE_MODEL

        prior = load_followup(BASELINE_MODEL)
        frame = self.grid.loc[self.grid.CallType.eq("tv") & self.grid.Distance.eq(100)]
        old, new = prior.predict(frame), self.model.predict(frame)
        np.testing.assert_allclose(new @ STATES[:, 2], old @ STATES[:, 2], atol=2e-14, rtol=0)
        diff = (new-old) @ STATES[:, 1]
        self.assertGreater(diff[frame.Context.eq("searching").to_numpy()][0], .05)
        self.assertTrue((diff[~frame.Context.eq("searching").to_numpy()] < 0).all())

    def test_default_model_inputs_are_frozen(self):
        identity = source_identity()
        from q3.conditional_rebuild import sha
        self.model.predict(self.grid, .2)
        for name, digest in identity["dependency_sha256"].items():
            self.assertEqual(sha(ROOT/name), digest)

    def test_invalid_architecture_or_loss_is_rejected(self):
        for loss in (-.01, .21, np.nan, True):
            with self.subTest(loss=loss), self.assertRaises(ValueError):
                self.model.predict(self.grid.iloc[:1], loss)
        with TemporaryDirectory() as folder:
            file = Path(folder) / "model.json"
            record = json.loads(DEFAULT_ARTIFACT.read_text(encoding="utf-8"))
            record["version"] = "unimplemented"
            file.write_text(json.dumps(record), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unsupported"):
                SignalScenario(file)
            record = json.loads(DEFAULT_ARTIFACT.read_text(encoding="utf-8"))
            record["baseline_model_sha256"] = "changed"
            file.write_text(json.dumps(record), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "baseline has changed"):
                SignalScenario(file)


class ContinuousNetBoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = SignalScenario()
        cls.observations = pd.read_csv(ROOT / "results/q3/derived_events.csv")

    def test_signed_polynomial_has_all_three_roots_including_narrow_dip(self):
        coefficients = np.poly([1., 1.00001, 2.])[::-1]
        roots = signed_roots(np.zeros(4), np.arange(4.), np.zeros(4),
                             coefficients, 4., 150., PARAMETERS)
        np.testing.assert_allclose(roots, [50., 50.0005, 100.], atol=2e-7, rtol=0)

    @staticmethod
    def tangent_case(depth):
        midpoint = expit(-.8)
        slope = 2*midpoint*(1-midpoint)
        intercept = depth-slope*.4-expit(-.8)
        fun = lambda d: expit(intercept+slope*np.log(d/50)+expit(-2*np.log(d/50)))
        roots = signed_roots([0., intercept], [0., slope], [0., 1.], [-1., 1.],
                             55., 115., PARAMETERS)
        return fun, roots

    def test_nonlinear_narrow_failure_and_reentry(self):
        fun, roots = self.tangent_case(-1e-8)
        middle = 50*np.exp(.4)
        expected = [brentq(lambda d: fun(d)-.5, 55, middle),
                    brentq(lambda d: fun(d)-.5, middle, 115)]
        np.testing.assert_allclose(roots, expected, atol=5e-8, rtol=0)
        result = da.continuous_range(fun, .5, 55, 115, roots)
        self.assertEqual(result.status, "crossing")
        self.assertAlmostEqual(result.radius_m, roots[0])
        self.assertEqual(result.later_intervals, [[roots[1], 115.]])

    def test_tangent_equality_keeps_near_interval_connected(self):
        fun, roots = self.tangent_case(0.)
        np.testing.assert_allclose(roots, [50*np.exp(.4)], atol=1e-8, rtol=0)
        result = da.continuous_range(fun, .5, 55, 115, roots)
        self.assertEqual(result.status, "right_censored")
        self.assertEqual(result.radius_m, 115)

    def test_exact_cancellation_plateau_and_near_equality(self):
        roots = signed_roots([0., 0., -1., -1.], [.2, .2, .4, .4], [0., 0., 1., 1.],
                             [-.1, .1, -.3, .3], 4., 256., PARAMETERS)
        self.assertEqual(roots, [])
        result = da.continuous_range(lambda _: .05, .05, 4., 256., roots)
        self.assertEqual(result.status, "right_censored")
        result = da.continuous_range(lambda d: .05-(d-4), .05, 4., 5., [4.])
        self.assertEqual(result.intervals, [[4., 4.]])

    def test_matched_control_support_is_applied(self):
        modified = self.observations.copy()
        take = modified.Context.eq("commuting") & modified.CallType.eq("control")
        modified.loc[take, "Distance"] = modified.loc[take, "Distance"].clip(lower=40, upper=100)
        support = matched_support(modified).set_index(["CallType", "Context"])
        for call in ("flat", "mod", "tv"):
            self.assertEqual(support.loc[(call, "commuting"), "support_min_m"], 40)
            self.assertEqual(support.loc[(call, "commuting"), "support_max_m"], 100)
        self.assertEqual(support.loc[("mod", "searching"), "support_status"], "group_unsupported")

    def test_weighted_net_roots_replay_model_and_time_retention(self):
        for weight in (0., .25, .5, .75, 1.):
            fun = lambda d: net_probability(self.model, "flat", "commuting", d, .15, weight, .9, .8)
            target = (fun(5.) + fun(150.))/2
            roots = net_threshold_roots(self.model, "flat", "commuting", .15, weight,
                                        target, 5., 150., .9, .8)
            self.assertTrue(roots)
            np.testing.assert_allclose([fun(d) for d in roots], target, atol=1e-10, rtol=0)
        with self.assertRaisesRegex(ValueError, "group of 8"):
            net_threshold_roots(self.model, "tv", "commuting", 0., 1., .05, 20., 150., Npenguins=4)

    def test_boundary_table_preserves_flags_and_first_continuous_part(self):
        clocks = {"contact": lambda t: 1., "recruitment": lambda t: .9 if t < 60 else 1.}
        table = boundary_table(self.model, self.observations, clocks, (0., .2), (.5, .7),
                               weights=(.5,), times=(60., 27.))
        self.assertEqual(len(table), 9*2*2*3*2)
        bad = table.CallType.eq("mod") & table.Context.eq("searching")
        self.assertTrue(table.loc[bad, "joint_status"].eq("unsupported").all())
        self.assertTrue(table.loc[bad, "joint_radius_m"].isna().all())
        for row in table.loc[~bad].itertuples():
            intervals = json.loads(row.joint_pass_intervals)
            if row.joint_status == "below_near":
                self.assertTrue(np.isnan(row.joint_radius_m))
            else:
                self.assertAlmostEqual(intervals[0][0], row.support_min_m)
                self.assertAlmostEqual(intervals[0][1], row.joint_radius_m)
                if row.joint_status == "right_censored":
                    self.assertAlmostEqual(row.joint_radius_m, row.support_max_m)


if __name__ == "__main__":
    unittest.main()
