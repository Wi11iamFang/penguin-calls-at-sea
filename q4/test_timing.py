"""Boundary tests for the finite-window Q4 timing scenarios."""
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from q3.joint import STATES
from .timing import (
    EmpiricalClock, clocks_from_events, control_time_bounds, critical_time,
    expected_responders, functional_union_bounds, thin_joint, time_transition,
    VideoClockMixture,
)


class TimingTests(unittest.TestCase):
    def setUp(self):
        self.clocks = {
            "heads": EmpiricalClock([0.0, 0.0, 2.5, 6.0]),
            "vocal": EmpiricalClock([1.5, 3.25, 10.0, 30.0]),
            "approach": EmpiricalClock([4.0, 8.5, 20.0, 60.0]),
        }
        self.p = np.array([0.20, 0.02, 0.15, 0.08, 0.15, 0.05, 0.20, 0.15])

    def test_exact_fractional_times_zero_mass_and_full_endpoint(self):
        clock = EmpiricalClock([0.0, 1.25, 1.25, 60.0])
        np.testing.assert_array_equal(clock.support, [0.0, 1.25, 60.0])
        np.testing.assert_array_equal(clock.cdf([0, 1.2499, 1.25, 59.999, 60]),
                                      [0.25, 0.25, 0.75, 0.75, 1.0])
        self.assertEqual(clock.n_zero, 1)
        with self.assertRaises(ValueError):
            clock.cdf(60.1)
        with self.assertRaises(ValueError):
            clock.cdf(-0.1)
        with self.assertRaises(ValueError):
            EmpiricalClock([])
        with self.assertRaises(ValueError):
            EmpiricalClock([np.nan])

    def test_joint_thinning_preserves_expected_margins(self):
        retained = np.array([1.0, 0.5, 0.25])
        transition = time_transition(retained)
        np.testing.assert_allclose(transition.sum(axis=1), 1)
        reduced = self.p @ transition
        np.testing.assert_allclose(reduced @ STATES, (self.p @ STATES) * retained,
                                   rtol=0, atol=1e-15)
        for eventual in range(8):
            for observed in range(8):
                if observed & eventual != observed:
                    self.assertEqual(transition[eventual, observed], 0.0)
        np.testing.assert_array_equal(time_transition([1, 1, 1]), np.eye(8))

    def test_full_time_exactly_recovers_vector_and_matrix(self):
        np.testing.assert_array_equal(thin_joint(self.p, self.clocks, 60), self.p)
        matrix = np.vstack([self.p, self.p[::-1]])
        np.testing.assert_array_equal(thin_joint(matrix, self.clocks, 60), matrix)

    def test_zero_time_retains_true_heads_mass(self):
        zero = thin_joint(self.p, self.clocks, 0)
        self.assertGreater(zero[4], 0)
        np.testing.assert_allclose(zero @ STATES, [(self.p @ STATES[:, 0]) * .5, 0, 0])
        np.testing.assert_allclose(zero[[1, 2, 3, 5, 6, 7]], 0)

    def test_union_bounds_and_independent_joint_agree(self):
        limits = functional_union_bounds(self.p, self.clocks, 10)
        independent = thin_joint(self.p, self.clocks, 10)
        has_function = (STATES[:, 1] + STATES[:, 2]) > 0
        self.assertAlmostEqual(limits["independent"], independent @ has_function)
        self.assertLessEqual(limits["lower"], limits["independent"])
        self.assertGreaterEqual(limits["upper"], limits["independent"])
        final = functional_union_bounds(self.p, self.clocks, 60)
        for key in ("lower", "independent", "upper"):
            self.assertAlmostEqual(final[key], self.p @ has_function)
        matrix = functional_union_bounds(np.vstack([self.p, self.p]), self.clocks, 10)
        self.assertEqual(matrix["lower"].shape, (2,))

    def test_union_bounds_include_conditional_extreme_couplings(self):
        only_both = np.zeros(8)
        only_both[3] = 1
        partial = {
            "heads": EmpiricalClock([1]),
            "vocal": EmpiricalClock([1, 3]),
            "approach": EmpiricalClock([1, 3]),
        }
        bounds = functional_union_bounds(only_both, partial, 2)
        self.assertEqual(bounds["lower"], .5)
        self.assertEqual(bounds["independent"], .75)
        self.assertEqual(bounds["upper"], 1)

    def test_critical_time_uses_exact_jump_and_equality(self):
        clock = EmpiricalClock([1.25, 3.5, 20, 60])
        value = critical_time(.2, clock, threshold=.1)
        self.assertEqual(value["status"], "sufficient")
        self.assertEqual(value["required_time_s"], 3.5)
        self.assertEqual(value["tolerable_time_loss_s"], 56.5)
        self.assertEqual(value["excess_at_required_time"], .1)
        self.assertEqual(critical_time(.2, clock, .2)["required_time_s"], 60.0)

    def test_critical_time_zero_probability_and_signal_priority(self):
        clock = EmpiricalClock([0, 1, 2, 3])
        value = critical_time(.2, clock, threshold=.05)
        self.assertEqual(value["status"], "at_zero")
        self.assertEqual(value["required_time_s"], 0)
        self.assertEqual(value["tolerable_time_loss_s"], 60)
        self.assertEqual(critical_time(0, clock, 0)["status"], "at_zero")
        blocked = critical_time(.8, clock, signal_pass=False)
        self.assertEqual(blocked["status"], "signal_failure")
        self.assertTrue(np.isnan(blocked["required_time_s"]))

    def test_insufficient_and_negative_excess_have_no_time_solution(self):
        clock = EmpiricalClock([0, 5])
        for delta, threshold in ((.04, .05), (0, .05), (-.1, .05), (-.1, 0)):
            result = critical_time(delta, clock, threshold)
            self.assertEqual(result["status"], "insufficient_at_60")
            self.assertTrue(np.isnan(result["required_time_s"]))
        with self.assertRaises(ValueError):
            critical_time(1.1, clock)
        with self.assertRaises(ValueError):
            critical_time(.2, clock, -0.1)
        with self.assertRaises(ValueError):
            critical_time(.2, clock, signal_pass="False")

    def test_unidentified_control_clock_bounds_collapse_at_full_time(self):
        clock = EmpiricalClock([0, 5, 10, 30])
        bounds = control_time_bounds(.3, .2, clock, 5)
        self.assertAlmostEqual(bounds["lower"], -.05)
        self.assertAlmostEqual(bounds["upper"], .15)
        full = control_time_bounds(.3, .2, clock, 60)
        self.assertAlmostEqual(full["lower"], .1)
        self.assertEqual(full["lower"], full["upper"])
        zero = control_time_bounds(.3, 0, clock, 5)
        self.assertEqual(zero["lower"], zero["upper"])

    def test_participating_counts_are_group_bounds(self):
        result = expected_responders(.3, 8)
        self.assertEqual(result["lower"], .3)
        self.assertAlmostEqual(result["expected"], 1.35)
        self.assertAlmostEqual(result["upper"], 2.4)
        self.assertEqual(expected_responders(.3, 8, 0)["expected"], .3)
        self.assertAlmostEqual(expected_responders(.3, 8, 1)["expected"], 2.4)
        one = expected_responders(.3, 1)
        self.assertEqual(one["lower"], one["expected"])
        self.assertEqual(one["expected"], one["upper"])
        with self.assertRaises(ValueError):
            expected_responders(.3, 0)
        with self.assertRaises(ValueError):
            expected_responders(.3, 1.5)
        with self.assertRaises(ValueError):
            expected_responders(.3, 8, 1.1)

    def test_official_event_counts_from_archived_derived_records(self):
        root = Path(__file__).resolve().parents[1]
        data = pd.read_csv(root / "results/q3/derived_events.csv")
        clocks = clocks_from_events(data)
        self.assertEqual({name: clock.n_events for name, clock in clocks.items()},
                         {"heads": 68, "vocal": 85, "approach": 23})
        self.assertEqual(clocks["heads"].n_zero, 9)
        self.assertEqual(clocks["vocal"].n_zero, 0)
        self.assertEqual(clocks["approach"].cdf(60), 1)
        self.assertAlmostEqual(clocks["approach"].cdf(27.0542955693), 22/23)


class VideoMixtureTests(unittest.TestCase):
    def setUp(self):
        self.clocks = {
            "heads": EmpiricalClock([0, 10]),
            "vocal": EmpiricalClock([10]),
            "approach": EmpiricalClock([10]),
        }
        self.p = np.zeros(8)
        self.p[3] = 1

    def test_mixture_averages_joint_transitions_before_probabilities(self):
        mixture = VideoClockMixture(self.clocks, [0, 1], eta=1)
        observed = mixture.apply(self.p)
        expected = .5 * thin_joint(self.p, self.clocks, 60) + .5 * thin_joint(self.p, self.clocks, 0)
        np.testing.assert_array_equal(observed, expected)
        self.assertEqual(observed[0], .5)
        self.assertEqual(observed[3], .5)
        incorrect = self.p @ time_transition(mixture.retentions())
        self.assertEqual(incorrect[1], .25)
        self.assertEqual(incorrect[2], .25)
        self.assertFalse(np.array_equal(observed, incorrect))
        union = mixture.union_bounds(self.p)
        self.assertEqual(union["lower"], .5)
        self.assertEqual(union["independent"], .5)
        self.assertEqual(union["upper"], .5)

    def test_eta_zero_and_zero_horizon_exactly_match_original_operator(self):
        mixture = VideoClockMixture(self.clocks, [.1, .8], eta=0)
        np.testing.assert_array_equal(mixture.apply(self.p), self.p)
        np.testing.assert_allclose(mixture.apply(self.p, 5), thin_joint(self.p, self.clocks, 5))
        at_zero = VideoClockMixture(self.clocks, [.1, .8], eta=1).apply(np.eye(8), 0)
        np.testing.assert_allclose(at_zero, time_transition([.5, 0, 0]))

    def test_weighted_marginal_clocks_and_critical_time(self):
        mixture = VideoClockMixture(self.clocks, [0, .8], eta=1, weights=[.25, .75])
        np.testing.assert_allclose(mixture.clock("vocal").cdf([0, 10, 50, 60]), [0, .25, 1, 1])
        np.testing.assert_allclose(mixture.clock("vocal").cdf(60), mixture.retentions()[1])
        result = critical_time(.1, mixture.clock("vocal"), .05)
        self.assertEqual(result["status"], "sufficient")
        self.assertAlmostEqual(result["required_time_s"], 50)
        limited = VideoClockMixture(self.clocks, [0, 1], eta=1).clock("vocal")
        self.assertEqual(critical_time(.06, limited, .05)["status"], "insufficient_at_60")

    def test_unknown_control_clock_with_some_full_windows(self):
        mixture = VideoClockMixture(self.clocks, [0, 1], eta=1)
        bounds = mixture.control_bounds(.4, .2, "vocal")
        self.assertAlmostEqual(bounds["lower"], 0)
        self.assertAlmostEqual(bounds["upper"], .1)
        ordinary = VideoClockMixture(self.clocks, [.3,.6], eta=0)
        full = ordinary.control_bounds(.4, .2, "vocal")
        self.assertEqual(full["lower"], full["upper"])
        self.assertAlmostEqual(full["lower"], .2)

    def test_missing_video_budgets_and_invalid_weights_fail(self):
        for losses in ([], [np.nan], [1.1], [-.1]):
            with self.assertRaises(ValueError):
                VideoClockMixture(self.clocks, losses, eta=.5)
        with self.assertRaises(ValueError):
            VideoClockMixture(self.clocks, [.1,.2], eta=1, weights=[.5,.4])
        with self.assertRaises(ValueError):
            VideoClockMixture(self.clocks, [.1,.2], eta=-1)

    def test_observed_complete_video_reference(self):
        from .shore import analyze
        tables, _ = analyze()
        videos = tables["video_budgets"]
        complete = videos[videos.complete_budget]
        root = Path(__file__).resolve().parents[1]
        clocks = clocks_from_events(pd.read_csv(root / "results/q3/derived_events.csv"))
        mixture = VideoClockMixture(clocks, complete.lost_fraction.to_numpy(), eta=1)
        np.testing.assert_allclose(mixture.retentions()[1:], [.9705882352941176, .9082125603864734],
                                   atol=1e-12, rtol=0)
        retained = mixture.apply(np.eye(8)) @ STATES
        np.testing.assert_allclose(retained, STATES * mixture.retentions(), atol=1e-12, rtol=0)
        self.assertAlmostEqual(mixture.effective_times().min(), 6.63594470046, places=9)


if __name__ == "__main__":
    unittest.main()
