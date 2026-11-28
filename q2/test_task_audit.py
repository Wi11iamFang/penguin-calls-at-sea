"""Meaningful decision and pass-set edge cases for the read-only Q2 audit."""
import json
import unittest

import numpy as np
import pandas as pd

from .task_audit import (threshold_audit, pass_set, raw_pass_sets,
                         near_reference_decomposition, validate_archived_design)
from .uncertainty import CALLS, DISTANCES, METRICS


def predictions(observed, predicted, statuses=None):
    n = len(observed)
    return pd.DataFrame(dict(model_id=["test"]*n, rule=["all"]*n, metric=["all"]*n,
        call=["flat"]*n, distance_m=list(range(1,n+1)), split=["interior"]*n,
        observed=observed, prediction=predicted, status=statuses or ["ok"]*n))


class ThresholdTests(unittest.TestCase):
    def test_high_accuracy_all_fail_is_only_constant_baseline(self):
        frame=predictions([.8]+[.2]*14,[.2]*15)
        scores,errors=threshold_audit(frame,[.7]);row=scores.iloc[0]
        self.assertEqual((row.tp,row.fn,row.fp,row.tn),(0,1,0,14))
        self.assertAlmostEqual(row.accuracy,14/15)
        self.assertEqual(row.accuracy,row.always_fail_accuracy)
        self.assertEqual(row.balanced_accuracy,.5)
        self.assertEqual(errors.error_type.to_list(),["false_fail"])

    def test_missing_class_is_not_perfect_balanced_accuracy(self):
        row=threshold_audit(predictions([.1,.2],[.1,.2]),[.7])[0].iloc[0]
        self.assertEqual(row.accuracy,1)
        self.assertTrue(np.isnan(row.sensitivity))
        self.assertTrue(np.isnan(row.balanced_accuracy))
        self.assertEqual(row.n_near_005,0)
        self.assertTrue(np.isnan(row.near_mae))

    def test_missing_or_failed_predictions_do_not_obtain_partial_scores(self):
        for values,status in [([.8,np.nan],["ok","unsupported"]),([.8,.2],["ok","failed"]),
                              ([.8,1.2],["ok","ok"])]:
            row=threshold_audit(predictions([.8,.2],values,status),[.5])[0].iloc[0]
            self.assertFalse(row.complete)
            self.assertEqual(row.n_expected,2)
            self.assertEqual(row.n_scored,1)
            for col in ("accuracy","sensitivity","specificity","balanced_accuracy","near_mae"):
                self.assertTrue(np.isnan(row[col]),col)

    def test_out_of_range_truth_is_an_error(self):
        with self.assertRaises(ValueError):
            threshold_audit(predictions([.8,1.2],[.8,.8]),[.5])


class ArchivedDesignTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame([dict(model_id='M7',rule=rule,metric=metric,
            call=call,distance_m=d,split='interior',observed=.6,prediction=.6,status='ok')
            for rule,metric in [('components',m) for m in METRICS]+[('mean','mean'),('all','all')]
            for call in CALLS for d in DISTANCES[1:-1]])

    def test_complete_design_accepts_but_missing_row_rejected(self):
        validate_archived_design(self.frame,['M7'])
        with self.assertRaises(ValueError):validate_archived_design(self.frame.iloc[1:],['M7'])

    def test_duplicate_or_absent_group_rejected(self):
        duplicate=pd.concat([self.frame,self.frame.iloc[[0]]],ignore_index=True)
        with self.assertRaises(ValueError):validate_archived_design(duplicate,['M7'])
        without=self.frame[self.frame.rule.ne('all')]
        with self.assertRaises(ValueError):validate_archived_design(without,['M7'])
        with self.assertRaises(ValueError):validate_archived_design(self.frame,['M4'])


class PassSetTests(unittest.TestCase):
    def test_near_failure_does_not_hide_later_passing_island(self):
        result=pass_set([4,8,16],[.2,.8,.2],.5)
        np.testing.assert_allclose(result['intervals'],[[6,12]])
        self.assertEqual(result['near_status'],'below_near')
        self.assertTrue(np.isnan(result['near_endpoint']))
        self.assertEqual(result['reentry_count'],1)

    def test_equality_plateau_and_singleton(self):
        plateau=pass_set([4,8,16,32],[.2,.5,.5,.2],.5)
        self.assertEqual(plateau['intervals'],[[8,16]])
        self.assertEqual(plateau['plateau_intervals'],[[8,16]])
        singleton=pass_set([4,8,16],[.2,.5,.2],.5)
        self.assertEqual(singleton['intervals'],[[8,8]])

    def test_multiple_intervals_and_boundaries(self):
        result=pass_set([4,8,16,32],[.8,.2,.8,.8],.5)
        np.testing.assert_allclose(result['intervals'],[[4,6],[12,32]])
        self.assertEqual(result['near_status'],'crossing')
        self.assertEqual(result['near_endpoint'],6)
        self.assertEqual(result['reentry_count'],1)
        self.assertTrue(result['passes_far'])
        self.assertEqual(pass_set([4,256],[.8,.8],.5)['near_status'],'right_censored')
        self.assertEqual(pass_set([4,256],[.2,.2],.5)['intervals'],[])

    def test_component_crossing_creates_internal_pass_island(self):
        # Each endpoint min is .2, but the minimum of the crossing components
        # reaches .5 inside 4--8 m. Joining the node minima would miss the island.
        parts=np.array([[.8,.2,.2,.2,.2,.2,.2],
                        [.2,.8,.8,.8,.8,.8,.8],
                        [.9,.9,.9,.9,.9,.9,.9]])
        rows=[dict(call='flat',metric=m,distance_m=d,observed_mean=parts[j,h])
              for j,m in enumerate(METRICS) for h,d in enumerate(DISTANCES)]
        results=raw_pass_sets(pd.DataFrame(rows),[.4])
        row=results[(results.rule=='all')&(results.coordinate=='distance')].iloc[0]
        np.testing.assert_allclose(json.loads(row.pass_intervals_m),[[16/3,20/3]])
        self.assertEqual(row.near_status,'below_near')
        self.assertTrue(np.isnan(row.last_input_passing_node_m))
        logrow=results[(results.rule=='all')&(results.coordinate=='log2')].iloc[0]
        np.testing.assert_allclose(json.loads(logrow.pass_intervals_m),[[2**(7/3),2**(8/3)]])

    def test_invalid_knots_fail_explicitly(self):
        for x,y in [([4,4],[.1,.2]),([4,8],[.1,np.nan]),([8,4],[.1,.2])]:
            with self.assertRaises(ValueError):pass_set(x,y,.5)

    def test_three_components_crossing_at_same_coordinate(self):
        # In the first segment f1=.8-.7t, f2=.5+.3t, f3=.59.
        # All cross at t=.3, potentially creating duplicate helper knots.
        # At tau=.58 the exact pass fractions are [4/15, 11/35].
        parts=np.array([[.8,.1,.1,.1,.1,.1,.1],
                        [.5,.8,.8,.8,.8,.8,.8],
                        [.59,.59,.59,.59,.59,.59,.59]])
        rows=[dict(call='flat',metric=m,distance_m=d,observed_mean=parts[j,h])
              for j,m in enumerate(METRICS) for h,d in enumerate(DISTANCES)]
        results=raw_pass_sets(pd.DataFrame(rows),[.58])
        fractions=np.array([4/15,11/35])
        for coordinate in ('distance','log2'):
            with self.subTest(coordinate=coordinate):
                row=results[(results.rule=='all')&(results.coordinate==coordinate)].iloc[0]
                expected=4+4*fractions if coordinate=='distance' else 2**(2+fractions)
                np.testing.assert_allclose(json.loads(row.pass_intervals_m),[expected],rtol=0,atol=1e-12)
                self.assertEqual(row.interval_count,1)
                self.assertEqual(row.near_status,'below_near')
                self.assertTrue(np.isnan(row.last_input_passing_node_m))


class DecompositionTests(unittest.TestCase):
    def test_rebound_stays_negative_and_identity_is_exact(self):
        frame=pd.DataFrame(dict(call=['flat']*3,metric=['envelope']*3,
            distance_m=[4,8,16],observed_mean=[.6,.8,.4]))
        result=near_reference_decomposition(frame)
        np.testing.assert_allclose(result.change_from_4m,[0,-.2,.2],atol=1e-14)
        np.testing.assert_allclose(result.initial_dissimilarity_at_4m+result.change_from_4m,
                                   result.total_dissimilarity,atol=1e-14)
        self.assertTrue(result.iloc[1].higher_correlation_than_4m)
        shuffled=near_reference_decomposition(frame.sample(frac=1,random_state=7))
        pd.testing.assert_frame_equal(result,shuffled)


if __name__=='__main__':unittest.main()
