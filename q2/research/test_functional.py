"""Independent mathematical, grouping and train-only preprocessing checks."""
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from . import functional as f

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(__file__).with_name("data") / "behavior_inputs.csv"
CURVES = ROOT / "results/q2/fusion/fitted_parameters.json"


class InputAndGroupingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = f.read_inputs(DATA)

    def test_event_pair_identity_and_each_rows_measurements(self):
        d = self.data
        original = pd.read_csv(DATA)
        self.assertEqual(len(d), 278)
        self.assertEqual(d.expID.nunique(), 139)
        self.assertTrue(d.groupby("expID").size().eq(2).all())
        net = (d.VocalNcalls > d.VocalNcallsBefore).astype(int)
        self.assertEqual(int(net.sum()), 81)
        np.testing.assert_array_equal(net, d.VocalYesNo)
        for field in ("Distance", "Npenguins", "VocalNcallsBefore"):
            left=d.set_index("source_row_1based")[field].sort_index()
            right=original.set_index("source_row_1based")[field].sort_index()
            np.testing.assert_array_equal(left, right)
        natural=d[d.Type.eq("call")].set_index("expID")
        controls=d[d.Type.eq("control")].set_index("expID")
        self.assertEqual(int((natural.Distance != controls.Distance).sum()),90)

    def test_control_inherits_natural_track_only_for_grouping(self):
        d=self.data
        tracks=d[d.Type.eq("call")].set_index("expID").PlaybackTrack
        expected=d.expID.map(tracks)
        np.testing.assert_array_equal(d.pair_track.astype(str),expected.astype(str))
        self.assertEqual(d.pair_track.nunique(),28)
        self.assertTrue(d.groupby("expID").pair_track.nunique().eq(1).all())
        self.assertEqual(d[d.Type.eq("control")].pair_track.nunique(),28)

    def test_outer_folds_never_split_pairs_or_tracks_and_cover_once(self):
        d=self.data
        for group in ("expID","pair_track"):
            seen=np.zeros(len(d),int)
            splits=list(f.make_splits(d,group=group,n_splits=5))
            self.assertEqual(len(splits),5)
            for train,test in splits:
                train=np.asarray(train,int);test=np.asarray(test,int)
                self.assertFalse(set(train)&set(test))
                self.assertFalse(set(d.iloc[train][group])&set(d.iloc[test][group]))
                self.assertFalse(set(d.iloc[train].expID)&set(d.iloc[test].expID))
                self.assertEqual(len(train)+len(test),len(d))
                seen[test]+=1
                inner=list(f.make_splits(d.iloc[train].reset_index(drop=True),group=group,n_splits=4))
                for a,b in inner:
                    sub=d.iloc[train].reset_index(drop=True)
                    self.assertFalse(set(sub.iloc[a][group])&set(sub.iloc[b][group]))
            np.testing.assert_array_equal(seen,np.ones(len(d),int))

    def test_baseline_has_shared_fixed_dimension_and_no_outcome_input(self):
        d=self.data
        x=f.base_design(d)
        self.assertEqual(x.shape,(278,13))
        changed=d.copy()
        changed["VocalNcalls"]+=100
        changed["VocalYesNo"]=1-changed.VocalYesNo
        np.testing.assert_array_equal(x,f.base_design(changed))


class CueTests(unittest.TestCase):
    def test_generalized_mean_values_order_and_scale(self):
        a=np.array([[.9,.9,.3],[.2,.5,.8],[.7,.7,.7]])
        w=np.ones(3)/3
        arithmetic=f.cue_score(a,1,w)
        geometric=f.cue_score(a,0,w)
        bottleneck=f.cue_score(a,-2,w)
        minimum=f.cue_score(a,"min",w)
        np.testing.assert_allclose(arithmetic,a.mean(1),rtol=1e-13,atol=1e-13)
        np.testing.assert_allclose(geometric,np.prod(a,axis=1)**(1/3),rtol=1e-13,atol=1e-13)
        np.testing.assert_allclose(bottleneck,np.mean(a**-2,axis=1)**(-.5),rtol=1e-13,atol=1e-13)
        self.assertTrue(np.all(minimum<=bottleneck+1e-12))
        self.assertTrue(np.all(bottleneck<=geometric+1e-12))
        self.assertTrue(np.all(geometric<=arithmetic+1e-12))
        for rho in (1,0,-2,"min"):
            np.testing.assert_allclose(f.cue_score(a*.7,rho,w),.7*f.cue_score(a,rho,w),atol=1e-12)

    def test_hard_min_is_not_minimum_of_weighted_components(self):
        a=np.array([[.8,.6,.4],[.2,.7,.9]])
        for weights in ([1/3]*3,[.4,.4,.2],[.25,.25,.5]):
            np.testing.assert_array_equal(f.cue_score(a,"min",weights),a.min(1))

    def test_frozen_curves_control_zero_and_no_natural_extrapolation(self):
        d=f.read_inputs(DATA)
        frozen=f.FrozenM7(CURVES)
        values=frozen.evaluate(d)
        self.assertEqual(values.shape,(278,3))
        np.testing.assert_array_equal(values[d.Type.eq("control")],0.)
        natural=d.Type.eq("call").to_numpy()
        self.assertTrue(np.all((values[natural]>0)&(values[natural]<=1)))
        for distance in (3.999,256.001):
            bad=d.copy();bad["Distance"]=bad.Distance.astype(float);bad.loc[bad.Type.eq("call").idxmax(),"Distance"]=distance
            with self.assertRaises(ValueError):frozen.evaluate(bad)
        edge=d[d.Type.eq("call")].iloc[:2].copy()
        edge["Distance"]=[4.,256.]
        self.assertTrue(np.isfinite(frozen.evaluate(edge)).all())


class TrainOnlyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=f.read_inputs(DATA)
        cls.train_ix,cls.test_ix=next(iter(f.make_splits(cls.data,group="expID",n_splits=5)))
        cls.train=cls.data.iloc[cls.train_ix].reset_index(drop=True)
        cls.test=cls.data.iloc[cls.test_ix].reset_index(drop=True)

    def test_by_type_linear_and_constant_cues_residualize_to_zero(self):
        d=self.train
        logd=np.log(d.Distance.to_numpy()/50.)
        offsets={"flat":1.,"mod":2.,"tv":3.,"control":99.}
        slopes={"flat":.2,"mod":-.1,"tv":.4,"control":10.}
        raw=np.array([offsets[c]+slopes[c]*v for c,v in zip(d.CallType,logd)])
        r=f.Residualizer().fit(d,raw)
        result=r.transform(d,raw)
        np.testing.assert_allclose(result,0.,atol=1e-11)
        # Transfer the same known relation to untouched test rows.
        test_log=np.log(self.test.Distance.to_numpy()/50.)
        raw_test=np.array([offsets[c]+slopes[c]*v for c,v in zip(self.test.CallType,test_log)])
        np.testing.assert_allclose(r.transform(self.test,raw_test),0.,atol=1e-11)
        const=np.array([offsets[c] for c in d.CallType])
        np.testing.assert_allclose(f.Residualizer().fit(d,const).transform(d,const),0.,atol=1e-11)

    def test_test_feature_changes_cannot_change_other_test_predictions(self):
        train,test=self.train,self.test
        y=(train.VocalNcalls>train.VocalNcallsBefore).astype(int).to_numpy()
        raw_train=np.log(train.Distance.to_numpy()/50.)**2
        raw_test=np.log(test.Distance.to_numpy()/50.)**2
        p1,_=f.fit_predict(train,test,y,raw_train,raw_test,1.)
        altered=test.copy();altered.loc[0,"Npenguins"]=float(altered.loc[0,"Npenguins"])*100
        changed_raw=raw_test.copy();changed_raw[0]+=1000
        p2,_=f.fit_predict(train,altered,y,raw_train,changed_raw,1.)
        np.testing.assert_allclose(p1[1:],p2[1:],rtol=0,atol=1e-11)
        self.assertTrue(np.isfinite(p2).all())

    def test_test_outcomes_cannot_change_predictions(self):
        train,test=self.train,self.test
        y=(train.VocalNcalls>train.VocalNcallsBefore).astype(int).to_numpy()
        raw_train=np.log(train.Distance.to_numpy()/50.)**2
        raw_test=np.log(test.Distance.to_numpy()/50.)**2
        p1,_=f.fit_predict(train,test,y,raw_train,raw_test,.1)
        altered=test.copy();altered["VocalNcalls"]=1000;altered["VocalYesNo"]=1-altered.VocalYesNo
        for name in ("target","y","net_vocal","observed"):
            if name in altered:altered[name]=1-altered[name]
        p2,_=f.fit_predict(train,altered,y,raw_train,raw_test,.1)
        np.testing.assert_allclose(p1,p2,rtol=0,atol=1e-12)

    def test_constant_extra_cue_cannot_turn_numerical_noise_into_prediction(self):
        train,test=self.train,self.test
        y=(train.VocalNcalls>train.VocalNcallsBefore).astype(int).to_numpy()
        p0,_=f.fit_predict(train,test,y,None,None,1.)
        p1,details=f.fit_predict(train,test,y,np.ones(len(train)),np.ones(len(test)),1.)
        np.testing.assert_allclose(p0,p1,rtol=0,atol=1e-10)
        self.assertEqual(details["extra_coefficient_standardized"],0.)

    def test_control_raw_cue_changes_are_ignored(self):
        train,test=self.train,self.test
        raw_train=np.log(train.Distance.to_numpy()/50.)**2
        raw_test=np.log(test.Distance.to_numpy()/50.)**2
        r=f.Residualizer().fit(train,raw_train)
        modified=raw_test.copy();modified[test.Type.eq("control")]=1e6
        a=r.transform(test,raw_test);b=r.transform(test,modified)
        np.testing.assert_allclose(a,b,rtol=0,atol=1e-12)
        np.testing.assert_array_equal(b[test.Type.eq("control")],0.)


if __name__=="__main__":
    unittest.main()
