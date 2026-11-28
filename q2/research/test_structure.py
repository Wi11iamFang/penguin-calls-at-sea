"""Frozen-design, historical-replay and train-only checks for structure replacement."""
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from . import functional as f
from . import structure as s

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(__file__).with_name("data") / "behavior_inputs.csv"
CURVES = ROOT / "results/q2/fusion/fitted_parameters.json"


class StructureDesignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = f.read_inputs(DATA)
        cls.cues = f.FrozenM7(CURVES).evaluate(cls.data)
        cls.train, cls.test = f.make_splits(cls.data, "expID", 5)[0]

    def test_free_is_original_design_and_compact_drops_only_three_slopes(self):
        original = f.base_design(self.data)
        np.testing.assert_array_equal(s.design(self.data, self.cues, "free"), original)
        np.testing.assert_array_equal(s.design(self.data, self.cues, "compact"),
                                      np.delete(original, [8, 9, 10], axis=1))
        self.assertEqual(len(s.feature_names("free")), 13)
        self.assertEqual(len(s.feature_names("compact")), 10)
        self.assertEqual(len(s.feature_names("acoustic")), 11)
        self.assertEqual(len(s.feature_names("quadratic")), 11)
        changed = self.data.copy()
        changed["VocalNcalls"] += 1000
        changed["observed"] = 1-changed.observed
        for method in s.METHODS:
            np.testing.assert_array_equal(s.design(changed, self.cues, method),
                                          s.design(self.data, self.cues, method))

    def test_acoustic_is_raw_mean_not_residual_and_control_is_zero(self):
        acoustic = s.design(self.data, self.cues, "acoustic")[:, -1]
        np.testing.assert_array_equal(acoustic, self.cues.mean(axis=1))
        np.testing.assert_array_equal(acoustic[self.data.Type.eq("control")], 0.)
        quadratic = s.design(self.data, self.cues, "quadratic")[:, -1]
        expected = np.where(self.data.Type.eq("call"), np.log(self.data.Distance/50.)**2, 0.)
        np.testing.assert_array_equal(quadratic, expected)
        self.assertGreater(float(acoustic[self.data.Type.eq("call")].mean()), 0.)
        invalid = self.cues.copy()
        invalid[self.data.Type.eq("control"), 0] = .1
        with self.assertRaises(ValueError):
            s.design(self.data, invalid, "acoustic")

    def test_free_replays_one_saved_outer_fold_including_selected_C(self):
        selection = pd.read_csv(ROOT/"results/q2/functional/pair/selections.csv")
        row = selection[selection.method.eq("base") & selection.outer_fold.eq(1)].iloc[0]
        train, test = self.data.iloc[self.train], self.data.iloc[self.test]
        p, details = s.fit_predict(train, test, train.observed.to_numpy(),
                                  self.cues[self.train], self.cues[self.test], "free", row.C)
        old = pd.read_csv(ROOT/"results/q2/functional/pair/oof.csv").set_index("source_row_1based")
        expected = old.loc[test.source_row_1based, "p_base"].to_numpy()
        np.testing.assert_array_equal(np.array([float(f"{value:.12g}") for value in p]), expected)
        np.testing.assert_array_equal(details["scaler_mean"], f.base_design(train).mean(axis=0))

    def test_held_rows_never_change_scaler_or_other_held_predictions(self):
        train = self.data.iloc[self.train].reset_index(drop=True)
        test = self.data.iloc[self.test].reset_index(drop=True)
        a, b = self.cues[self.train], self.cues[self.test]
        for method in ("compact", "acoustic", "quadratic"):
            p1, first = s.fit_predict(train, test, train.observed.to_numpy(), a, b, method, .1)
            changed = test.copy()
            i = int(np.flatnonzero(changed.Type.eq("call"))[0])
            changed.loc[i, "Npenguins"] = 1e6
            changed.loc[i, "Distance"] = 250.
            changed["VocalNcalls"] = 1000
            changed["observed"] = 1-changed.observed
            changed_cues = b.copy()
            changed_cues[i] = [.1, .2, .3]
            p2, second = s.fit_predict(train, changed, train.observed.to_numpy(),
                                      a, changed_cues, method, .1)
            for key in ("scaler_mean", "scaler_scale", "model_coefficients", "intercept"):
                np.testing.assert_array_equal(first[key], second[key])
            np.testing.assert_array_equal(np.delete(p1, i), np.delete(p2, i))
            np.testing.assert_array_equal(first["scaler_mean"], s.design(train, a, method).mean(axis=0))

    def test_C_selection_uses_frozen_tie_rule_without_cross_model_selection(self):
        table = pd.DataFrame([
            dict(candidate="acoustic", candidate_order=2, C=10., inner_brier=.2),
            dict(candidate="acoustic", candidate_order=2, C=.1, inner_brier=.2+1e-14),
            dict(candidate="free", candidate_order=1, C=1., inner_brier=.1),
        ])
        selected = s.choose(table, "acoustic")
        self.assertEqual(selected.candidate, "acoustic")
        self.assertEqual(selected.C, .1)


class BootstrapAndDecisionTests(unittest.TestCase):
    def test_all_planned_cluster_contrasts_have_direct_mean_difference(self):
        oof = pd.DataFrame(dict(expID=[1, 1, 2, 2], pair_track=["a", "a", "b", "b"],
            Type=["call", "control", "call", "control"], observed=[1, 0, 0, 1],
            p_compact=[.6, .1, .4, .2], p_free=[.7, .2, .3, .4],
            p_acoustic=[.8, .1, .2, .3], p_quadratic=[.5, .3, .3, .5]))
        result = s.bootstrap_comparisons(oof, "expID", draws=100, seed=41)
        self.assertEqual(len(result), 36)
        self.assertTrue((result.lower <= result.difference+1e-14).all())
        self.assertTrue((result.upper >= result.difference-1e-14).all())
        for row in result.itertuples():
            block = oof if row.subset == "all" else oof[oof.Type.eq(
                "call" if row.subset == "natural" else "control")]
            a, b, y = block["p_"+row.method], block["p_"+row.reference], block.observed
            value = float(np.mean((a-y)**2-(b-y)**2)) if row.metric == "brier" else (
                f.binary_log_loss(y, a)-f.binary_log_loss(y, b))
            self.assertAlmostEqual(row.difference, value, places=14)
        permuted = s.bootstrap_comparisons(oof.iloc[[3, 0, 2, 1]], "expID", 100, 41)
        np.testing.assert_allclose(result[["difference", "lower", "upper"]],
                                   permuted[["difference", "lower", "upper"]], atol=1e-14)

    @staticmethod
    def comparisons():
        return pd.DataFrame([
            dict(validation=label, subset=subset, method="acoustic", reference="free",
                 metric=metric, difference=-.001, lower=-.003, upper=.001)
            for label in ("pair", "track") for subset in ("all", "natural")
            for metric in ("brier", "log_loss")])

    def test_tolerance_requires_both_overall_intervals_and_natural_point_checks(self):
        table = self.comparisons()
        self.assertEqual(s.compression_decision(table)["compression_tolerance_status"], "satisfied")
        # Natural uncertainty is reported; only its point estimate is in this protocol's gate.
        table.loc[table.subset.eq("natural"), "upper"] = .1
        self.assertEqual(s.compression_decision(table)["compression_tolerance_status"], "satisfied")
        table.loc[table.validation.eq("track") & table.subset.eq("all"), "upper"] = .003
        self.assertEqual(s.compression_decision(table)["compression_tolerance_status"], "uncertain")
        table.loc[table.validation.eq("track") & table.subset.eq("natural") &
                  table.metric.eq("brier"), "difference"] = .003
        self.assertEqual(s.compression_decision(table)["compression_tolerance_status"], "not_satisfied")
        self.assertEqual(s.compression_decision(self.comparisons().query("validation=='pair'"))[
            "compression_tolerance_status"], "incomplete_validation")

    def test_log_loss_conflict_does_not_change_the_tolerance_into_adoption(self):
        table = self.comparisons()
        table.loc[table.metric.eq("log_loss"), "difference"] = .01
        result = s.compression_decision(table)
        self.assertEqual(result["compression_tolerance_status"], "satisfied")
        self.assertTrue(result["any_log_loss_direction_conflict"])
        self.assertFalse(result["unconditional_adoption_recommended"])
        self.assertFalse(result["changed_production_model"])
        self.assertEqual(result["behavior_coefficients_including_intercept"],
                         dict(compact=11, free=14, acoustic=12, quadratic=12))
        self.assertEqual(result["upstream_M7_parameter_count"], 27)


if __name__ == "__main__":
    unittest.main()
