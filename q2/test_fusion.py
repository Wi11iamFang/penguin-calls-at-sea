"""Fusion-specific algorithm, leakage, scoring and interface checks."""
import json
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from .__main__ import DIST,CALLS,METRICS
from .fusion import validation,validation_scores,target_cube
from .fusion_models import FUSION_METHODS,fit_fusion,serialize,restore,predict_supported
from .models import continuous_range


class ModelTests(unittest.TestCase):
    def test_sigmoid_known_curve(self):
        truth=.87/(1+(DIST/94.)**1.7)
        fitted=fit_fusion('M7',DIST,truth)
        np.testing.assert_allclose(fitted(DIST),truth,atol=1e-6)
        self.assertAlmostEqual(fitted.params['midpoint_m'],94.,places=3)

    def test_serialization_and_support(self):
        y=np.array([.8,.85,.7,.72,.6,.4,.2])
        for method in FUSION_METHODS:
            c=fit_fusion(method,DIST,y)
            copy=restore(json.loads(json.dumps(serialize(c,method))))
            np.testing.assert_array_equal(c(DIST),copy(DIST))
            with self.assertRaises(ValueError):predict_supported(copy,[3.99,256.1])
            for invalid in [[],[np.nan],[np.inf]]:
                with self.assertRaises(ValueError):predict_supported(copy,invalid)
            self.assertTrue(np.isfinite(predict_supported(copy,[4,256])).all())

    def test_positive_mixture_preserves_component_constraints(self):
        y=np.array([.8,.85,.7,.72,.6,.4,.2]); d=np.linspace(4,256,3001)
        mix=fit_fusion('BLEND',DIST,y)
        a=fit_fusion('M7',DIST,y); b=fit_fusion('SPLINE_LOG',DIST,y)
        np.testing.assert_allclose(mix(d),.5*(a(d)+b(d)),atol=1e-12)
        self.assertTrue((np.diff(mix(d))<=1e-9).all())

    def test_partial_failure_never_receives_full_score(self):
        f=pd.DataFrame(dict(model_id=['bad']*2,rule=['mean']*2,prediction=[.6,np.nan],
                            error=[.01,np.nan],status=['ok','failed']))
        s=validation_scores(f,['model_id','rule']).iloc[0]
        self.assertTrue(np.isnan(s.mae));self.assertEqual(s.n_scored,1)
        self.assertEqual(s.n_expected,2);self.assertEqual(s.failures,1)


class FusionResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out=Path(__file__).resolve().parents[1]/'results/q2/fusion'
        cls.held=pd.read_csv(cls.out/'validation_predictions.csv')
        cls.summary=pd.read_csv(cls.out/'distance_summary.csv')

    def test_denominators_folds_and_aggregate_predictions(self):
        main=self.held[self.held.split=='interior']
        self.assertEqual(len(main),11*75)
        for (model,call,d),g in main.groupby(['model_id','call','distance_m']):
            c=g[g.rule=='components']
            self.assertEqual(len(c),3)
            self.assertNotIn(int(d),[int(v) for v in g.train_distances.iloc[0].split(',')])
            self.assertIn('4',g.train_distances.iloc[0].split(','))
            self.assertIn('256',g.train_distances.iloc[0].split(','))
            for r,fn in [('mean',np.mean),('all',np.min)]:
                row=g[g.rule==r].iloc[0]
                self.assertAlmostEqual(row.prediction,fn(c.prediction),places=9)
                self.assertAlmostEqual(row.observed,fn(c.observed),places=9)
        s=pd.read_csv(self.out/'validation_scores.csv')
        for r,n in [('mean',15),('all',15),('components',45)]:
            self.assertTrue((s[s.rule==r].n_scored==n).all())

    def test_held_responses_cannot_tune_selected_models(self):
        altered=self.summary.copy();altered.loc[altered.distance_m==32,'mean']=.12345
        got=validation(altered,models=['M7','M4'])
        a=self.held[(self.held.distance_m==32)&self.held.model_id.isin(['M7','M4'])]
        b=got[got.distance_m==32]; keys=['model_id','rule','call','metric']
        np.testing.assert_allclose(a.sort_values(keys).prediction,b.sort_values(keys).prediction,atol=1e-9)

    def test_reported_critical_counterexamples(self):
        r=pd.read_csv(self.out/'raw_first_crossings.csv')
        tv=r[(r.call=='twovoice')&(r.rule=='mean')&(r.threshold==.7)].iloc[0]
        self.assertAlmostEqual(tv.radius_m,15.828281,places=5)
        self.assertEqual(tv.left_passing_node_m,8);self.assertEqual(tv.right_failing_node_m,16)
        c=pd.read_csv(self.out/'completion_bounds.csv')
        tv=c[(c.call=='twovoice')&(c.rule=='mean')&(c.threshold==.7)].iloc[0]
        self.assertAlmostEqual(tv.lower_radius_m,15.706365,places=5)
        self.assertAlmostEqual(tv.upper_radius_m,144.847105,places=5)

    def test_selected_roles_and_same_model_controls(self):
        rec=pd.read_csv(self.out/'recommended_threshold_grid.csv')
        self.assertEqual(set(zip(rec.model_id,rec.rule)),{('M7','mean'),('M4','all')})
        allr=pd.read_csv(self.out/'threshold_ranges.csv')
        a=allr[(allr.scenario=='baseline')&(allr.weight=='equal')&allr.rule.isin(['mean','all'])]
        p=a.pivot(index=['model_id','call','threshold'],columns='rule',values='radius_m').dropna()
        self.assertTrue((p['all']<=p['mean']+1e-6).all())

    def test_selected_threshold_grid_against_exact_roots(self):
        records=json.loads((self.out/'fitted_parameters.json').read_text())
        saved=pd.read_csv(self.out/'recommended_threshold_grid.csv')
        for row in saved[saved.status=='crossing'].itertuples():
            curves=[restore(next(v for v in records if v['model_id']==row.model_id and
                       v['call']==row.call and v['metric']==m)) for m in METRICS]
            def f(d):
                y=np.array([v([d])[0] for v in curves])
                return (y.mean() if row.rule=='mean' else y.min())-row.threshold
            root=brentq(f,4,256,xtol=1e-10)
            self.assertLess(abs(root-row.radius_m),.001)


if __name__=='__main__':unittest.main()
