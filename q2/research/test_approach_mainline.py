"""Selected-only routing, evidence locks and reusable acoustic model contracts."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from . import acoustic_approach as a
from . import approach_mainline as m
from . import functional as f
from . import structure as s


class EvidenceAndExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.selection = m.load_selection()

    def test_policy_routes_only_acoustic_and_preserves_uncertain_evidence(self):
        result = self.selection
        self.assertEqual(result["policy"]["selected_method"], "acoustic")
        self.assertFalse(result["decision"]["clear_exploratory_gain"])
        self.assertEqual(result["decision"]["precision_maintenance_status"], "uncertain")
        for key, value in (("selected_method", "compact"), ("target", "VocalYesNo == 1"),
                           ("predictive_gain_proven", True)):
            changed = copy.deepcopy(result["policy"])
            changed[key] = value
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder)/"policy.json"
                path.write_text(json.dumps(changed), encoding="utf-8")
                with self.assertRaises(ValueError):
                    m.load_selection(path)

    def test_manifest_and_decision_hash_locks_fail_before_any_fitting(self):
        for field in ("validated_run_manifest_sha256", "validation_decision_sha256"):
            changed = copy.deepcopy(self.selection["policy"])
            changed[field] = "0"*64
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder)/"policy.json"
                path.write_text(json.dumps(changed), encoding="utf-8")
                with patch.object(s, "fit_predict") as fit:
                    with self.assertRaises(ValueError):
                        m.load_selection(path)
                fit.assert_not_called()

    def test_selected_OOF_and_scores_keep_source_numeric_strings_exactly(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            result = m.export_selected(self.selection, out)
            fields, exported = m._read_csv(out/"selected_oof.csv")
            self.assertEqual(result["selected_oof_rows"], 556)
            self.assertEqual([field for field in fields if field.startswith("p_")], ["p_acoustic"])
            for validation in ("pair", "track"):
                original_fields, original = m._read_csv(self.selection["run_folder"]/validation/"oof.csv")
                chosen = [row for row in exported if row["validation"] == validation]
                self.assertEqual(len(chosen), 278)
                for saved, row in zip(chosen, original):
                    for field in original_fields:
                        if field in fields:
                            self.assertEqual(saved[field], row[field])
                    self.assertEqual(saved["method"], "acoustic")
            original_fields, original = m._read_csv(self.selection["run_folder"]/"scores.csv")
            selected_fields, selected = m._read_csv(out/"selected_scores.csv")
            self.assertEqual(original_fields, selected_fields)
            self.assertEqual(selected, [row for row in original if row["method"] == "acoustic"])
            for path in out.glob("*.csv"):
                self.assertNotIn(b"\r\n", path.read_bytes())

    def test_complete_entry_fits_exactly_15_tuning_plus_one_selected_model(self):
        calls = []
        def fake_fit(train, test, y, train_cues, test_cues, method, C):
            calls.append((method, float(C), len(train), len(test)))
            self.assertEqual(method, "acoustic")
            np.testing.assert_array_equal(y, train.observed)
            k = len(s.feature_names(method))
            return np.full(len(test), .5), dict(feature_names=list(s.feature_names(method)),
                scaler_mean=[0.]*k, scaler_scale=[1.]*k, model_coefficients=[0.]*k,
                intercept=0., iterations=1, residualization="none")
        # No statistical fits occur in this routing test. All outputs live in a
        # temporary directory and are removed without publishing a branch model.
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(m, "DEFAULT_OUT", Path(folder)), patch.object(s, "fit_predict", side_effect=fake_fit):
                result = m.run(out=Path(folder))
                model = json.loads((Path(folder)/"final_model.json").read_text(encoding="utf-8"))
                self.assertFalse(result["nested_OOF_recomputed"])
                self.assertFalse(model["predictive_gain_proven"])
                self.assertFalse(model["Q3_joint_replaced"])
                self.assertEqual(result["fitted_methods"], ["acoustic"])
        self.assertEqual(len(calls), 16)
        self.assertEqual({method for method, _, _, _ in calls}, {"acoustic"})
        self.assertEqual([sum(C == candidate for _, C, _, _ in calls[:15]) for candidate in f.CS], [5, 5, 5])
        self.assertTrue(all(n_train < 278 for _, _, n_train, _ in calls[:15]))
        self.assertEqual(calls[-1][2:], (278, 278))


class PredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = a.read_inputs(m.ROOT/"q2/research/data/behavior_inputs.csv")
        cls.curves = m.ROOT/"results/q2/fusion/fitted_parameters.json"
        cls.cues = f.FrozenM7(cls.curves).evaluate(cls.frame)
        train, test = f.make_splits(cls.frame, "expID", 5)[0]
        cls.test = cls.frame.iloc[test].copy()
        probability, details = s.fit_predict(cls.frame.iloc[train], cls.test,
            cls.frame.observed.to_numpy()[train], cls.cues[train], cls.cues[test], "acoustic", .1)
        cls.probability = probability
        cls.artifact = m.model_artifact(details, .1, cls.curves, cls.frame.iloc[train], f.sha(m.POLICY))

    def test_artifact_prediction_replays_selected_fit_and_ignores_outcomes(self):
        actual = m.predict(self.test, self.artifact, self.curves)
        np.testing.assert_allclose(actual, self.probability, rtol=0, atol=1e-13)
        changed = self.test.copy()
        changed["observed"] = 1-changed.observed
        changed["ApproachYesNo"] = 1-changed.ApproachYesNo
        changed["VocalNcalls"] += 1000
        np.testing.assert_array_equal(m.predict(changed, self.artifact, self.curves), actual)
        # Prediction grids can omit Type; it is inferred from the known CallType.
        np.testing.assert_array_equal(m.predict(changed.drop(columns="Type"), self.artifact, self.curves), actual)

    def test_unknown_labels_invalid_counts_and_out_of_support_are_rejected(self):
        for field, value in (("CallType", "twovoice"), ("Context", "unknown"),
                ("Type", "unknown"), ("Npenguins", 0.), ("Npenguins", np.inf),
                ("VocalNcallsBefore", -1.), ("VocalNcallsBefore", np.nan),
                ("Distance", 3.999), ("Distance", 256.001), ("Distance", np.inf)):
            changed = self.test.copy()
            if field in ("Distance", "Npenguins", "VocalNcallsBefore"):
                changed[field] = changed[field].astype(float)
            changed.loc[changed.index[0], field] = value
            with self.assertRaises((ValueError, TypeError)):
                m.predict(changed, self.artifact, self.curves)
        changed = self.test.iloc[:2].copy()
        changed["Distance"] = [4., 256.]
        self.assertTrue(np.isfinite(m.predict(changed, self.artifact, self.curves)).all())

    def test_final_artifact_checks_method_feature_scaler_and_M7_hash(self):
        for field, value in (("selected_method", "compact"), ("target", "net_vocal"),
                             ("C", 100.), ("feature_names", ["wrong"])):
            artifact = copy.deepcopy(self.artifact)
            artifact[field] = value
            with self.assertRaises(ValueError):
                m.predict(self.test, artifact, self.curves)
        artifact = copy.deepcopy(self.artifact)
        artifact["frozen_M7"]["sha256"] = "0"*64
        with self.assertRaises(ValueError):
            m.predict(self.test, artifact, self.curves)
        artifact = copy.deepcopy(self.artifact)
        artifact["scaler_scale"][0] = 0.
        with self.assertRaises(ValueError):
            m.predict(self.test, artifact, self.curves)


class TrainingOnlyTuningTests(unittest.TestCase):
    def test_selected_C_uses_five_pair_folds_and_training_only_scaling(self):
        rows = []
        for pair in range(1, 16):
            call = f.CALLS[(pair-1) % 3]
            for natural in (True, False):
                rows.append(dict(source_row_1based=len(rows)+1, expID=pair, pair_track=f"t{pair}",
                    Type="call" if natural else "control", CallType=call if natural else "control",
                    Context=f.CONTEXTS[(pair-1) % 3], Distance=10.+pair*7., Npenguins=8.,
                    VocalNcallsBefore=float(pair % 2), observed=int(natural and pair % 4 == 0)))
        frame = pd.DataFrame(rows)
        cues = f.FrozenM7(m.ROOT/"results/q2/fusion/fitted_parameters.json").evaluate(frame)
        original_fit = s.fit_predict
        calls = []
        def observed_fit(train, test, y, train_cues, test_cues, method, C):
            self.assertEqual(method, "acoustic")
            self.assertFalse(set(train.expID) & set(test.expID))
            self.assertFalse(set(train.source_row_1based) & set(test.source_row_1based))
            np.testing.assert_array_equal(y, train.observed)
            probability, details = original_fit(train, test, y, train_cues, test_cues, method, C)
            np.testing.assert_array_equal(details["scaler_mean"], s.design(train, train_cues, method).mean(axis=0))
            calls.append((method, float(C)))
            return probability, details
        with patch.object(s, "fit_predict", side_effect=observed_fit):
            result = m.select_C(frame, cues)
        self.assertEqual(len(calls), 15)
        self.assertEqual(len(result["fold_scores"]), 15)
        self.assertEqual(len(result["oof"]), 90)
        self.assertEqual(len(result["preprocessing"]), 15)
        self.assertTrue(result["tuning"].scope.eq(m.TUNING_SCOPE).all())
        self.assertEqual(int(result["tuning"].selected.sum()), 1)
        for C, block in result["oof"].groupby("C"):
            self.assertEqual(len(block), 30)
            self.assertEqual(block.source_row_1based.nunique(), 30)
            direct = float(((block.p_acoustic-block.observed)**2).mean())
            row = result["tuning"][result["tuning"].C.eq(C)].iloc[0]
            self.assertAlmostEqual(row.inner_brier, direct, places=14)


if __name__ == "__main__":
    unittest.main()
