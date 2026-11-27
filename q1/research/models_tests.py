"""Focused safeguards for task identity, imputation boundaries and probability scoring."""
import unittest

import numpy as np
import pandas as pd

from q1.research.models import (
    CLASSES, MODELS, PROB, _audit_record, expressions,
    optional_table_matrix, paired_comparisons, summarise,
)


class ResearchModelTests(unittest.TestCase):
    def test_optional_measurements_do_not_change_task_a(self):
        data = pd.DataFrame({"Duration": [.3, .4, .5], "F01": [260, 280, 290],
            "Fpeak": [780, 840, 300], "Q25": [500, 520, 530],
            "Q50": [800, 830, 850], "Q75": [1000, 1100, 1150],
            "F02": [np.nan, np.nan, 310], "PulseRate": [np.nan, 28, 30]})
        changed = data.copy()
        changed["F02"] = [320., 340., np.nan]
        changed["PulseRate"] = [27., np.nan, 60.]
        first, second = expressions(data), expressions(changed)
        for name in MODELS:
            if name.startswith("A_"):
                np.testing.assert_array_equal(first[name], second[name])
        self.assertFalse(np.array_equal(first["B_flags"], second["B_flags"]))

    def test_imputation_ignores_test_distribution(self):
        base = np.ones((5, 2))
        values = np.array([[np.nan, 10.], [300., 20.], [320., np.nan],
                           [np.nan, np.nan], [1000., 1000.]])
        train = np.array([0, 1, 2])
        matrix, median = optional_table_matrix(base, values, train)
        adversarial = values.copy()
        adversarial[4] = [1e9, 1e9]
        other, other_median = optional_table_matrix(base, adversarial, train)
        np.testing.assert_array_equal(median, [310., 15.])
        np.testing.assert_array_equal(median, other_median)
        np.testing.assert_array_equal(matrix[train], other[train])
        np.testing.assert_allclose(matrix[3, -2:], np.log([310., 15.]))
        self.assertNotEqual(matrix[4, -1], other[4, -1])

    def test_group_overlap_is_rejected_even_for_distinct_rows(self):
        data = pd.DataFrame({"row_id": [1, 2, 3, 4]})
        dates = np.array(["a", "b", "c", "a"])
        with self.assertRaises(AssertionError):
            _audit_record(data, dates, np.array([0, 1, 2, 0]), "test", "a", "model",
                          "outer_fit", np.array([0, 1, 2]), np.array([3]))

    @staticmethod
    def simple_predictions(all_models=False):
        records = []
        for model in MODELS if all_models else ("A_common",):
            for rule in ("ordinary", "balanced"):
                for i, label in enumerate(CLASSES):
                    p = np.full(3, .1)
                    p[i] = .8
                    decision = label if rule == "ordinary" else CLASSES[(i+1) % 3]
                    records.append(dict(validation="date_holdout", task=model[0],
                        model=model, rule=rule, row_id=i+1, date=f"day{i}", actual=label,
                        predicted=decision, **dict(zip(PROB, p))))
        return pd.DataFrame(records)

    def test_probability_scores_ignore_decision_adjustment(self):
        scores, _ = summarise(self.simple_predictions())
        ordinary = scores[scores.rule == "ordinary"].iloc[0]
        balanced = scores[scores.rule == "balanced"].iloc[0]
        self.assertEqual(ordinary.accuracy, 1.)
        self.assertEqual(balanced.accuracy, 0.)
        self.assertAlmostEqual(ordinary.log_loss, -np.log(.8))
        self.assertAlmostEqual(ordinary.brier, .06)
        self.assertEqual(ordinary.log_loss, balanced.log_loss)
        self.assertEqual(ordinary.brier, balanced.brier)

    def test_identical_predictions_give_zero_paired_differences(self):
        contrasts = paired_comparisons(self.simple_predictions(all_models=True), 200)
        fields = ["delta_ba", "delta_ba_lower", "delta_ba_upper", "delta_logloss",
                  "delta_logloss_lower", "delta_logloss_upper"]
        np.testing.assert_allclose(contrasts[fields], 0., atol=1e-15)
        self.assertTrue((contrasts.bootstrap_valid < 200).all())
        self.assertTrue((contrasts.bootstrap_valid > 0).all())


if __name__ == "__main__":
    unittest.main()
