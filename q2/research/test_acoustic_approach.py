"""Target isolation, train-only rare-event rates and fixed approach decisions."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from . import acoustic_approach as a
from . import functional as f
from . import structure as s

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(__file__).with_name("data")/"behavior_inputs.csv"
CURVES = ROOT/"results/q2/fusion/fitted_parameters.json"


class TargetAndReuseTests(unittest.TestCase):
    def test_original_snapshot_is_validated_then_retargeted_only_in_memory(self):
        before = f.sha(DATA)
        original, approach = f.read_inputs(DATA), a.read_inputs(DATA)
        self.assertEqual(int(original.observed.sum()), 81)
        self.assertEqual(int(approach.original_net_vocal.sum()), 81)
        self.assertEqual(int(approach.observed.sum()), 23)
        np.testing.assert_array_equal(approach.observed, approach.ApproachYesNo)
        np.testing.assert_array_equal(approach.original_net_vocal, original.observed)
        self.assertEqual(int(approach.loc[approach.Type.eq("control"), "observed"].sum()), 0)
        self.assertEqual(f.sha(DATA), before)
        self.assertEqual(int(f.read_inputs(DATA).observed.sum()), 81)

    def test_invalid_or_changed_approach_flags_are_rejected(self):
        original = f.read_inputs(DATA)
        for value in (np.nan, .5, 2):
            changed = original.copy()
            changed["ApproachYesNo"] = changed.ApproachYesNo.astype(float)
            changed.loc[0, "ApproachYesNo"] = value
            with patch.object(f, "read_inputs", return_value=changed):
                with self.assertRaises(ValueError):
                    a.read_inputs(DATA)
        changed = original.copy()
        changed["ApproachYesNo"] = 0
        with patch.object(f, "read_inputs", return_value=changed):
            with self.assertRaises(ValueError):
                a.read_inputs(DATA)

    def test_all_four_frozen_designs_are_identical_after_target_conversion(self):
        original, approach = f.read_inputs(DATA), a.read_inputs(DATA)
        cues = f.FrozenM7(CURVES).evaluate(approach)
        self.assertEqual(a.MODEL_METHODS, s.METHODS)
        for method in a.MODEL_METHODS:
            np.testing.assert_array_equal(s.design(original, cues, method),
                                          s.design(approach, cues, method))

    def test_nested_four_model_fit_is_called_once_then_only_rescored(self):
        frame = a.read_inputs(DATA)
        cues = f.FrozenM7(CURVES).evaluate(frame)
        oof = frame[["source_row_1based", "expID", "pair_track", "Type", "CallType", "observed"]].copy()
        oof["outer_fold"] = 0
        for fold, (_, held) in enumerate(f.make_splits(frame, "expID", 5), 1):
            oof.loc[held, "outer_fold"] = fold
        for method in a.MODEL_METHODS:
            oof["p_"+method] = .1
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(s, "validate", return_value={"oof": oof}) as nested:
                result = a.validate(frame, cues, Path(directory), "expID", bootstrap=20)
        self.assertEqual(nested.call_count, 1)
        np.testing.assert_array_equal(nested.call_args.args[0].observed, frame.ApproachYesNo)
        self.assertEqual(set(result["scores"].method), set(a.METHODS))
        self.assertEqual(len(result["rate_references"]), 15)
        self.assertEqual(len(result["paired_differences"]), 60)


class RateAndScoringTests(unittest.TestCase):
    @staticmethod
    def oof():
        result = pd.DataFrame(dict(expID=[1, 1, 2, 2, 3, 3],
            pair_track=["a", "a", "b", "b", "c", "c"], outer_fold=[1, 1, 2, 2, 3, 3],
            Type=["call", "control"]*3, observed=[1, 0, 0, 0, 1, 0]))
        for method in a.METHODS:
            result["p_"+method] = [.7, .1, .3, .2, .6, .05]
        return result

    def test_Jeffreys_rates_use_only_corresponding_outer_training_rows(self):
        oof = self.oof()
        predicted, records = a.add_rate_references(oof)
        first = predicted.outer_fold.eq(1)
        np.testing.assert_allclose(predicted.loc[first, "p_global_rate"], (1+.5)/(4+1))
        self.assertAlmostEqual(predicted.loc[0, "p_type_rate"], (1+.5)/(2+1))
        self.assertAlmostEqual(predicted.loc[1, "p_type_rate"], .5/(2+1))
        self.assertTrue((predicted.loc[predicted.Type.eq("control"), "p_type_rate"] > 0).all())
        changed = oof.copy()
        changed.loc[first, "observed"] = 1-changed.loc[first, "observed"]
        modified, _ = a.add_rate_references(changed)
        np.testing.assert_array_equal(predicted.loc[first, ["p_global_rate", "p_type_rate"]],
                                      modified.loc[first, ["p_global_rate", "p_type_rate"]])
        self.assertEqual(len(records), 9)

    def test_event_loss_decomposition_AP_and_zero_event_controls(self):
        oof = self.oof()
        scores, calibration = a.summarize(oof)
        self.assertEqual(len(scores), 18)
        control = scores[scores.subset.eq("control")]
        self.assertTrue(control.average_precision.isna().all())
        self.assertTrue(control.positive_brier.isna().all())
        self.assertTrue(control.positive_log_loss.isna().all())
        self.assertTrue((control.n_positive == 0).all())
        for row in scores.itertuples():
            if row.n_positive and row.n_negative:
                self.assertAlmostEqual(row.brier,
                    (row.n_positive*row.positive_brier+row.n_negative*row.negative_brier)/row.n)
                self.assertAlmostEqual(row.log_loss,
                    (row.n_positive*row.positive_log_loss+row.n_negative*row.negative_log_loss)/row.n)
            elif row.n_positive == 0:
                self.assertAlmostEqual(row.brier, row.negative_brier)
                self.assertAlmostEqual(row.log_loss, row.negative_log_loss)
        natural = scores[scores.subset.eq("natural")]
        np.testing.assert_array_equal(natural.average_precision, 1.)
        self.assertEqual(len(calibration), 90)
        for (method, subset), block in calibration.groupby(["method", "subset"]):
            row = scores[scores.method.eq(method) & scores.subset.eq(subset)].iloc[0]
            self.assertEqual(int(block.n.sum()), row.n)
            self.assertEqual(int(block.n_positive.sum()), row.n_positive)

    def test_planned_bootstrap_preserves_point_losses_and_identical_predictions(self):
        table = a.bootstrap_comparisons(self.oof(), draws=30, seed=42)
        self.assertEqual(len(table), 60)
        np.testing.assert_array_equal(table[["difference", "lower", "upper"]], 0.)
        self.assertEqual(set(zip(table.method, table.reference)), set(a.COMPARISONS))


class DecisionTests(unittest.TestCase):
    @staticmethod
    def comparisons():
        rows = []
        for validation, difference, upper in (("pair", -.003, -.001), ("track", -.001, .001)):
            for reference, metric, point, high in (
                ("compact", "brier", difference, upper),
                ("compact", "log_loss", -.01, .01),
                ("type_rate", "brier", -.001, .002)):
                rows.append(dict(validation=validation, method="acoustic", reference=reference,
                    subset="natural", metric=metric, difference=point, lower=-.02, upper=high))
        return pd.DataFrame(rows)

    def test_gain_and_maintenance_require_their_separate_fixed_checks(self):
        data = self.comparisons()
        result = a.decision(data)
        self.assertTrue(result["clear_exploratory_gain"])
        self.assertEqual(result["precision_maintenance_status"], "satisfied")
        # Gain fails but the less demanding, explicitly separate maintenance check can pass.
        data.loc[data.validation.eq("pair") & data.reference.eq("compact") &
                 data.metric.eq("brier"), "upper"] = .001
        result = a.decision(data)
        self.assertFalse(result["clear_exploratory_gain"])
        self.assertTrue(result["precision_maintenance_satisfied"])
        data.loc[data.validation.eq("track") & data.reference.eq("compact") &
                 data.metric.eq("brier"), "upper"] = .003
        self.assertEqual(a.decision(data)["precision_maintenance_status"], "uncertain")

    def test_log_loss_cost_type_rate_and_missing_scheme_cannot_be_hidden(self):
        data = self.comparisons()
        data.loc[data.metric.eq("log_loss") & data.validation.eq("pair"), "difference"] = .001
        result = a.decision(data)
        self.assertFalse(result["clear_exploratory_gain"])
        self.assertEqual(result["precision_maintenance_status"], "not_satisfied_with_cost")
        data = self.comparisons()
        data.loc[data.reference.eq("type_rate") & data.validation.eq("track"), "difference"] = .0001
        self.assertFalse(a.decision(data)["clear_exploratory_gain"])
        data = self.comparisons().query("validation=='pair'")
        result = a.decision(data)
        self.assertEqual(result["clear_gain_status"], "incomplete_validation")
        self.assertEqual(result["precision_maintenance_status"], "incomplete_validation")
        self.assertFalse(result["unconditional_adoption_recommended"])
        self.assertFalse(result["Q3_joint_replacement_tested"])


if __name__ == "__main__":
    unittest.main()
