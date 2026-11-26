"""Meaningful algorithm/definition checks, run with python -m unittest q2.test_q2."""
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from sklearn.isotonic import IsotonicRegression
from .models import fit, pool, continuous_range, METHODS
from .__main__ import cross_validate, DIST, CALLS, METRICS


class AlgorithmTests(unittest.TestCase):
    def test_pava_against_independent_library(self):
        rng = np.random.default_rng(912)
        for _ in range(100):
            y = rng.uniform(-1, 1, 7)
            _, got = pool(DIST, y)
            want = IsotonicRegression(increasing=False).fit_transform(DIST, y)
            np.testing.assert_allclose(got, want, atol=1e-12)

    def test_cir_center_and_boundary(self):
        x, y = pool(np.array([4,8,16,32.]), np.array([.9,.5,.7,.1]), True)
        np.testing.assert_allclose(x, [4,12,32]); np.testing.assert_allclose(y, [.9,.6,.1])
        x, y = pool(np.array([4,8,16,32.]), np.array([.5,.9,.3,.1]), True)
        np.testing.assert_allclose(x, [4,6,16,32]); np.testing.assert_allclose(y, [.7,.7,.3,.1])
        x, _ = pool(np.array([4,8,16,32.]), np.array([.9,.5,.5,.1]), True)
        np.testing.assert_allclose(x, [4,12,32])

    def test_first_crossing_rebound_plateau_and_boundaries(self):
        x = np.array([4,8,16,32,64.])
        r = continuous_range(x, [.9,.6,.6,.4,.8], .6)
        self.assertAlmostEqual(r['radius_m'], 16)
        self.assertIn('(8.0, 16.0)', r['plateau_intervals'])
        self.assertEqual(continuous_range(x, [.2,.9,.8,.7,.6], .5)['status'], 'below_near')
        self.assertEqual(continuous_range(x, [.9,.8,.7,.6,.5], .5)['status'], 'right_censored')

    def test_supported_boundary_policy(self):
        for m in ['M5','M6']:
            c = fit(m, [8,16,32,64], [.8,.7,.5,.4])
            self.assertTrue(np.isnan(c([4,256])).all())
        c = fit('M0', [8,16,32,64], [.8,.7,.5,.4])
        self.assertNotEqual(c([4])[0], c([8])[0])

    def test_constrained_spline_over_full_window(self):
        y = np.array([.3,.8,.7,.9,.4,.6,.1])
        c = fit('M4', DIST, y)
        v = c(np.linspace(4,256,10001))
        self.assertTrue(np.all(np.diff(v) <= 1e-8))
        self.assertTrue(np.all((-1 <= v) & (v <= 1)))


class ResultTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = Path(__file__).resolve().parents[1]/'results/q2'
        cls.summary = pd.read_csv(cls.out/'distance_summary.csv')

    def test_fold_integrity_and_macro_scores(self):
        p = pd.read_csv(self.out/'validation_predictions.csv')
        main = p[p.split=='interior']
        self.assertEqual(len(main), 315)
        for row in main.itertuples():
            train = [int(v) for v in row.train_distances.split(',')]
            self.assertNotIn(row.distance_m, train)
            self.assertIn(4, train); self.assertIn(256, train)
        s = pd.read_csv(self.out/'validation_scores.csv').set_index('method')
        for m, g in main.groupby('method'):
            self.assertEqual(len(g),45)
            self.assertAlmostEqual(float(abs(g.prediction-g.observed).mean()), s.loc[m,'mae'], places=9)

    def test_held_distance_response_cannot_affect_prediction(self):
        original = pd.read_csv(self.out/'validation_predictions.csv')
        mutated = self.summary.copy()
        mutated.loc[mutated.distance_m==32, 'mean'] = .12345
        changed = cross_validate(mutated)
        cols = ['method','call','metric']
        a = original[original.distance_m==32].sort_values(cols).prediction.to_numpy()
        b = changed[changed.distance_m==32].sort_values(cols).prediction.to_numpy()
        np.testing.assert_allclose(a,b,atol=1e-9)

    def test_threshold_grid_against_exact_cubic_roots(self):
        from numpy.polynomial import Polynomial
        max_error = 0.
        for method in ['M3','M4']:
            for call in CALLS:
                curves = []
                for metric in METRICS:
                    s = self.summary[(self.summary.call==call)&(self.summary.metric==metric)].sort_values('distance_m')
                    curves.append(fit(method, s.distance_m, s['mean']))
                c = np.mean([v.params['coef'] for v in curves],axis=0)
                pol = Polynomial([c[0],3*(c[1]-c[0]),3*(c[0]-2*c[1]+c[2]),-c[0]+3*c[1]-3*c[2]+c[3]])
                grid = np.linspace(4,256,4097)
                for t in [.5,.6,.7]:
                    roots = (pol-t).roots()
                    roots = sorted(r.real for r in roots if abs(r.imag)<1e-10 and 0<r.real<1)
                    if pol(0)<t or not roots: continue
                    exact = 4+252*roots[0]
                    approx = continuous_range(grid, np.mean([v(grid) for v in curves],axis=0),t)['radius_m']
                    max_error = max(max_error, abs(exact-approx))
        self.assertLess(max_error, .001)

    def test_all_rule_never_exceeds_mean(self):
        r = pd.read_csv(self.out/'threshold_ranges.csv')
        r = r[(r.weight=='equal') & r.rule.isin(['mean','all'])]
        p = r.pivot(index=['method','scenario','call','threshold'],columns='rule',values='radius_m').dropna()
        self.assertTrue((p['all'] <= p['mean']+1e-7).all())


if __name__ == '__main__':
    unittest.main()
