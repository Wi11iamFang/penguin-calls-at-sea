"""Tests for scope, order and exact threshold semantics, without biological IID claims."""
import unittest
import numpy as np
import pandas as pd
from .uncertainty import (summary_cells, pava_nodes, first_range, completion_bounds,
                          missing_sensitivity, row_order_diagnostic, raw_rebound_diagnostics)


def constant_rows(nodes):
    return np.broadcast_to(np.asarray(nodes,float), (3,3,300,7)).copy()


class CompletionTests(unittest.TestCase):
    def test_sorted_means_are_bitwise_permutation_invariant(self):
        rng=np.random.default_rng(12)
        raw=rng.uniform(-1,1,(3,3,300,7)); raw[rng.random(raw.shape)<.2]=np.nan
        a=summary_cells(raw); b=summary_cells(raw[:,:,rng.permutation(300),:])
        for key in a: np.testing.assert_array_equal(a[key],b[key])

    def test_completion_endpoints_and_no_missing_collapse(self):
        raw=constant_rows([.9,.8,.7,.6,.5,.4,.2])
        original=summary_cells(raw)
        np.testing.assert_array_equal(original['completion_low'],original['completion_high'])
        raw[:,:,100:,:]=np.nan
        s=summary_cells(raw)
        np.testing.assert_allclose(s['completion_low'],np.broadcast_to((np.array([.9,.8,.7,.6,.5,.4,.2])-2)/3,(3,3,7)))
        np.testing.assert_allclose(s['completion_high'],np.broadcast_to((np.array([.9,.8,.7,.6,.5,.4,.2])+2)/3,(3,3,7)))
        r=completion_bounds(raw,[.5])
        self.assertTrue((r.lower_status=='below_near').all())
        self.assertTrue(r.lower_radius_m.isna().all())
        self.assertTrue((r.lower_clipped_bound_m==4).all())
        self.assertTrue((r.upper_status=='right_censored').all())
        self.assertTrue((r.upper_radius_m==256).all())

    def test_pava_order_for_arbitrary_completions(self):
        rng=np.random.default_rng(17)
        raw=rng.uniform(-.5,1,(3,3,300,7)); missing=rng.random(raw.shape)<.25
        raw[missing]=np.nan; s=summary_cells(raw)
        lower=pava_nodes(s['completion_low']); upper=pava_nodes(s['completion_high'])
        for _ in range(12):
            completed=raw.copy(); completed[missing]=rng.uniform(-1,1,missing.sum())
            fitted=pava_nodes(summary_cells(completed)['mean'])
            self.assertTrue((lower<=fitted+1e-12).all())
            self.assertTrue((fitted<=upper+1e-12).all())
            for rule in ['mean','all']:
                for k in range(3):
                    lo=first_range(lower[k],.2,rule,'log2')['clipped_bound_m']
                    val=first_range(fitted[k],.2,rule,'log2')['clipped_bound_m']
                    hi=first_range(upper[k],.2,rule,'log2')['clipped_bound_m']
                    self.assertLessEqual(lo,val+1e-9); self.assertLessEqual(val,hi+1e-9)

    def test_invalid_data_fails_closed(self):
        raw=constant_rows([.9,.8,.7,.6,.5,.4,.2]); raw[0,0,:,1]=np.nan
        with self.assertRaises(ValueError): summary_cells(raw)
        with self.assertRaises(ValueError): summary_cells(np.zeros((3,3,30,7)))
        raw=constant_rows([.9,.8,.7,.6,.5,.4,.2]); raw[0,0,0,0]=1.01
        with self.assertRaises(ValueError): summary_cells(raw)

    def test_bounded_missing_means_preserve_legal_endpoints_and_complete_nodes(self):
        raw = constant_rows([.9,.8,.75,.65,.55,.45,.25])
        raw[2,:,150:,4:6] = np.nan
        legal = completion_bounds(raw,[.5])
        result = missing_sensitivity(raw,legal,[.5])
        tv = result['completion_conditional_bounds'].query("rule=='mean' and call=='twovoice'")
        cross = tv.loc[np.isclose(tv.delta,.10)].iloc[0]
        self.assertAlmostEqual(cross.lower_radius_m,64.)
        self.assertAlmostEqual(cross.upper_radius_m,128.)
        self.assertTrue(np.all(np.diff(tv.lower_clipped_bound_m) <= 1e-9))
        self.assertTrue(np.all(np.diff(tv.upper_clipped_bound_m) >= -1e-9))
        legal_tv = legal.query("rule=='mean' and call=='twovoice'").iloc[0]
        self.assertLessEqual(legal_tv.lower_clipped_bound_m,cross.lower_radius_m)
        self.assertGreaterEqual(legal_tv.upper_clipped_bound_m,cross.upper_radius_m)
        node = result['observed_node_guarantees'].query("rule=='mean' and call=='twovoice' and distance_m==16").iloc[0]
        self.assertAlmostEqual(node.completion_low,.75)
        self.assertAlmostEqual(node.completion_high,.75)
        self.assertEqual(node.status,'always_pass')


class CrossingTests(unittest.TestCase):
    def test_raw_first_dip_not_later_final_crossing(self):
        nodes=[.8,.9,.69,.8,.75,.6,.2]
        r=first_range(np.array([nodes]*3),.7)
        self.assertAlmostEqual(r['radius_m'],8+8*(.9-.7)/(.9-.69))
        self.assertEqual(r['left_passing_node_m'],8)
        self.assertEqual(r['right_failing_node_m'],16)
        self.assertEqual(r['later_passing_nodes'],2)
        tables=raw_rebound_diagnostics(constant_rows(nodes),[.7])
        mean=tables['raw_first_crossings'].query("rule=='mean'")
        self.assertTrue((mean.n_observed_downcrossings==2).all())
        self.assertTrue((mean.bracket_basis=='observed_distance_means').all())

    def test_plateau_right_edge_and_boundary_flags(self):
        r=first_range(np.array([[.9,.7,.7,.7,.6,.5,.3]]*3),.7,coordinate='log2')
        self.assertAlmostEqual(r['radius_m'],32)
        self.assertEqual(r['plateau_intervals'],'[[8.0,32.0]]')
        r=first_range(np.full((3,7),.6),.7)
        self.assertEqual(r['status'],'below_near'); self.assertTrue(np.isnan(r['radius_m']))
        r=first_range(np.full((3,7),.7),.7)
        self.assertEqual(r['status'],'right_censored'); self.assertEqual(r['radius_m'],256)

    def test_min_of_components_not_line_between_node_minima(self):
        # The weakest component switches inside 4--8 m. Both endpoint minima
        # are .4, but all three components exceed .5 in the middle. Starting at
        # 4 still fails; a later pass must not restore the connected range.
        p=np.array([[.4,.9,.3,.2,.1,0,-.1],[.9,.4,.3,.2,.1,0,-.1],[1,1,1,1,1,1,1]])
        self.assertEqual(first_range(p,.5,'all')['status'],'below_near')
        # An already-passing near endpoint uses the component's true crossing,
        # not the linearly joined endpoint minima: component 2 crosses at 7.2.
        p[0,0]=.6
        self.assertAlmostEqual(first_range(p,.5,'all')['radius_m'],7.2)


class RowOrderTests(unittest.TestCase):
    def test_counterexample_retains_27_draws_not_ci(self):
        raw=constant_rows([.9,.8,.75,.65,.5,.4,.2])
        raw[:,:,0:100,:]-=.10; raw[:,:,200:300,:]+=.09
        result=row_order_diagnostic(raw,[.7])
        self.assertEqual(len(result),9)
        self.assertTrue((result.ordered_draws==27).all())
        self.assertTrue(result.anonymous_cell_mean_unchanged.all())
        self.assertTrue((result.interpretation=='counterexample_only_no_inferential_coverage').all())
        widths=result.legacy_clipped_q975_m-result.legacy_clipped_q025_m
        self.assertGreater(widths.max()-widths.min(),1.)

    def test_reproducible_seed_and_boundary_counts(self):
        raw=constant_rows([.9,.8,.75,.65,.5,.4,.2])
        a=row_order_diagnostic(raw,[.95,.1],seed=99)
        b=row_order_diagnostic(raw,[.95,.1],seed=99)
        pd.testing.assert_frame_equal(a,b)
        self.assertTrue((a.loc[a.threshold==.95,'draws_below_near']==27).all())
        self.assertTrue(a.loc[a.threshold==.95,'arbitrary_block_point_m'].isna().all())
        self.assertTrue((a.loc[a.threshold==.1,'draws_right_censored']==27).all())


if __name__=='__main__': unittest.main()
