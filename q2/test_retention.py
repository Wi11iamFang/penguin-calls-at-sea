"""Denominator, missingness and threshold semantics of retention summaries."""
import unittest
import numpy as np
import pandas as pd
from .retention import retention_summary, passing_summary


class RetentionTests(unittest.TestCase):
    def test_dimensions_equality_and_complete_bounds(self):
        table = retention_summary(np.full((3,3,300,7), .6))
        self.assertEqual(len(table), 189)
        at = table[table.threshold == .6]
        self.assertTrue(at.mean_pass.all())
        self.assertTrue((at.passing_comparisons == 300).all())
        self.assertTrue((at.observed_passing_share == 1).all())
        np.testing.assert_array_equal(table.planned_300_passing_lower,
                                      table.planned_300_passing_upper)

    def test_missing_bounds_and_mean_pass_can_hide_low_share(self):
        # Known 64 m counterexample's denominators, represented synthetically.
        raw = np.r_[np.full(136,.9), np.full(114,.49), np.full(50,np.nan)]
        row = passing_summary(raw, .7)
        self.assertTrue(row['mean_pass'])
        self.assertEqual((row['passing_comparisons'],row['valid_comparisons'],
                          row['missing_comparisons']), (136,250,50))
        self.assertEqual(row['observed_passing_share'], .544)
        self.assertAlmostEqual(row['planned_300_passing_lower'], 136/300)
        self.assertEqual(row['planned_300_passing_upper'], .62)

    def test_permutations_preserve_exact_summary(self):
        rng = np.random.default_rng(11)
        raw = rng.uniform(-1,1,(3,3,300,7))
        raw[rng.random(raw.shape)<.1] = np.nan
        pd.testing.assert_frame_equal(retention_summary(raw),
                                      retention_summary(raw[:,:,rng.permutation(300),:]))

    def test_legal_extremes_and_all_missing_fail(self):
        row = passing_summary(np.r_[np.full(150,-1.),np.full(150,1.)], -1)
        self.assertEqual(row['observed_passing_share'], 1)
        with self.assertRaises(ValueError): passing_summary(np.full(300,np.nan), .7)

    def test_invalid_values_and_shape_fail(self):
        for raw in [np.zeros((3,3,30,7)), np.full((3,3,300,7), np.inf),
                    np.full((3,3,300,7), 1.01)]:
            with self.assertRaises(ValueError): retention_summary(raw)
        raw = np.zeros((3,3,300,7)); raw[0,0,:,0] = np.nan
        with self.assertRaises(ValueError): retention_summary(raw)
        with self.assertRaises(ValueError): passing_summary(np.zeros(299), .7)

    def test_invalid_or_duplicate_thresholds_fail(self):
        raw = np.zeros((3,3,300,7))
        for taus in [[], [.5,.5], [np.nan], [np.inf], [1.01], [-1.01], .5]:
            with self.assertRaises(ValueError): retention_summary(raw, taus)
        for tau in [np.nan, np.inf, -1.01, [.5]]:
            with self.assertRaises(ValueError): passing_summary(np.zeros(300), tau)


if __name__ == '__main__': unittest.main()
