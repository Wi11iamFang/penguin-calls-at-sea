"""Regression checks for result-equivalent, fold-local orchestration."""
import unittest

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from . import cues, dual_grid, models


class OptimizationTests(unittest.TestCase):
    def test_cached_preprocessing_and_classifier_match_pipeline(self):
        rng = np.random.default_rng(27)
        x = rng.normal(size=(24, 7))
        y = np.tile(np.arange(3), 8)
        train, test = np.arange(18), np.arange(18, 24)
        tx, vx = models._prepare_additive_fold(x, y, train, test)
        before = tx.copy()
        for c in models.C_VALUES:
            _, reference = models._fit_additive(x, y, train, test, c)
            cached = models._fit_prepared_additive(tx, y[train], vx, c)
            np.testing.assert_allclose(cached, reference, atol=1e-14, rtol=0)
            np.testing.assert_array_equal(tx, before)

    def test_preprocessing_never_learns_from_held_rows(self):
        rng = np.random.default_rng(41)
        x = rng.normal(size=(24, 7)); y = np.tile(np.arange(3), 8)
        train, test = np.arange(18), np.arange(18, 24)
        tx, vx = models._prepare_additive_fold(x, y, train, test)
        changed = x.copy(); changed[test] = 10000
        changed_tx, changed_vx = models._prepare_additive_fold(changed, y, train, test)
        np.testing.assert_array_equal(tx, changed_tx)
        self.assertFalse(np.array_equal(vx, changed_vx))

    def test_batched_permutation_keeps_same_rng_draws(self):
        peak = np.array([302., 901., 924., 609., 920.])
        first = np.array([280., 290., 300., 295., 305.])
        second = np.array([301., 310., 307., 313., 319.])
        blocks = [np.array([0, 1]), np.array([2, 3, 4])]
        count, seed = 47, 81
        actual = dual_grid.permutation_statistics(peak, first, second, blocks, count, seed)
        rng = np.random.default_rng(seed); records = []
        for _ in range(count):
            shuffled = second.copy()
            for block in blocks: shuffled[block] = rng.permutation(second[block])
            _, _, d1, d2, union = dual_grid.grid_distances(peak, first, shuffled)
            difference = d1 - union
            records.append([difference.mean(), np.median(difference), (d2 < d1).sum()])
        np.testing.assert_array_equal(actual.iloc[:, 1:].to_numpy(), records)

    def test_resampled_spearman_uses_resampled_ties(self):
        x = np.array([1., 2., 3., 4.]); y = np.array([3., 1., 4., 2.])
        indices = np.array([0, 0, 0, 1, 2, 3])
        expected = cues.correlation(rankdata(x[indices]), rankdata(y[indices]))
        incorrect = cues.correlation(rankdata(x)[indices], rankdata(y)[indices])
        actual = cues._beat_metrics_arrays(x[indices], y[indices])["spearman"]
        self.assertAlmostEqual(actual, expected)
        self.assertNotAlmostEqual(actual, incorrect)
        frame = pd.DataFrame({"delta_f":x[indices], "PulseRate":y[indices], "date":"one"})
        for key in cues.BEAT_METRICS:
            self.assertEqual(cues.beat_metrics(frame)[key], cues._beat_metrics_arrays(x[indices], y[indices])[key])


if __name__ == "__main__":
    unittest.main()
