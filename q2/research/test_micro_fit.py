"""Scope and numerical checks for the isolated micro experiment."""
import unittest
import numpy as np
from ..__main__ import DIST
from .micro_fit import fit,value,passing_summary


class MicroTests(unittest.TestCase):
    def test_same_shape_recovered_under_both_losses(self):
        y=value([.87,np.log(94),1.7],DIST)
        for robust in [False,True]:
            parameters,_=fit(DIST,y,robust)
            np.testing.assert_allclose(value(parameters,DIST),y,atol=1e-6)

    def test_held_response_does_not_affect_fitting(self):
        y=value([.87,np.log(94),1.7],DIST);keep=DIST!=32
        changed=y.copy();changed[~keep]=.01
        for robust in [False,True]:
            a,_=fit(DIST[keep],y[keep],robust)
            b,_=fit(DIST[keep],changed[keep],robust)
            np.testing.assert_array_equal(value(a,[32]),value(b,[32]))

    def test_share_can_differ_from_mean_pass(self):
        # Every comparison is in the table; equality counts as passing.
        raw=np.r_[np.full(180,.65),np.full(120,.4)]
        row=passing_summary(raw,.5)
        self.assertGreater(row['observed_mean'],.5)
        self.assertEqual(row['observed_passing_share'],.6)
        self.assertEqual(row['planned_300_passing_lower'],row['planned_300_passing_upper'])

    def test_missing_slots_only_widen_deterministic_bounds(self):
        raw=np.r_[np.full(150,.6),np.full(100,.2),np.full(50,np.nan)]
        row=passing_summary(raw,.5)
        self.assertEqual(row['valid_comparisons'],250)
        self.assertEqual(row['observed_passing_share'],.6)
        self.assertEqual(row['planned_300_passing_lower'],.5)
        self.assertAlmostEqual(row['planned_300_passing_upper'],2/3)
        for values in [np.full(300,np.nan),np.full(300,np.inf),np.full(300,1.1)]:
            with self.assertRaises(ValueError):passing_summary(values,.5)


if __name__=='__main__':unittest.main()
