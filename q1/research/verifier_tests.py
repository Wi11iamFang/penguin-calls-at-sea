"""Negative regressions for complete run contracts, using archived OOF fixtures.

No model is trained and no production output is changed. Source measurements in
the fixture are reconstructed from the committed cues table; CLI integration
separately validates original Data01 bytes through q1.data.load_data.
"""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from q1.research import artifacts
from q1.research.verify import verify


REPO = Path(__file__).resolve().parents[2]
ARCHIVE = REPO / "results/q1/research"


class VerifierContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (ARCHIVE/"cues.csv").is_file():
            raise unittest.SkipTest("Committed legacy OOF fixtures are unavailable")
        cues = pd.read_csv(ARCHIVE/"cues.csv").sort_values("row_id")
        cls.data = cues.rename(columns={"call":"CallType"}).copy()
        cls.data["Date"] = pd.to_datetime(cls.data.date).dt.strftime("%d/%m/%Y")
        cls.metadata = json.loads((ARCHIVE/"run_manifest.json").read_text(encoding="utf-8"))
        cls.metadata["plots_requested"] = False

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="q1-verifier-")
        self.container = Path(self.temporary.name).resolve()
        if not self.container.is_relative_to(Path(tempfile.gettempdir()).resolve()):
            raise RuntimeError("Unexpected temporary directory")
        self.bundle = artifacts.begin_run(self.container, dict(self.metadata))
        self.reset_payload()

    def tearDown(self):
        self.temporary.cleanup()

    def reset_payload(self):
        for name in artifacts.REQUIRED_NUMERIC:
            shutil.copyfile(ARCHIVE/name, self.bundle/name)
        self.reseal()

    def reseal(self):
        # Intentionally rehash malicious fixtures so semantic checks, not hashes,
        # must reject them. This operation is confined to this temporary run.
        manifest = json.loads((self.bundle/artifacts.MANIFEST).read_text(encoding="utf-8"))
        manifest["status"] = "running"
        artifacts.atomic_json(self.bundle/artifacts.MANIFEST, manifest)
        artifacts.seal_run(self.bundle)

    def edit(self, name, fn):
        frame = pd.read_csv(self.bundle/name)
        frame = fn(frame)
        frame.to_csv(self.bundle/name,index=False)

    def test_reference_run_can_be_validated_and_published(self):
        result = verify(self.data,self.bundle,staging=True,write=False)
        self.assertEqual(result["prediction_groups"],36)
        self.assertEqual(result["training_boundary_records_checked"],357)
        self.assertFalse((self.bundle/artifacts.VERIFICATION).exists())
        artifacts.complete_run(self.container,self.bundle,result)
        published = verify(self.data,self.container)
        self.assertTrue(published["passed"])
        self.assertEqual(published["run_id"],result["run_id"])

    def test_semantic_damage_is_rejected_even_when_resealed(self):
        def drop_group():
            for name in ["predictions.csv","scores.csv"]:
                self.edit(name,lambda d:d[~((d.model=="A_full")&(d.validation=="year_forward"))])
        def change_task():
            self.edit("predictions.csv",lambda d:d.assign(task="A"))
        def change_date():
            self.edit("predictions.csv",lambda d:d.assign(date="2099-01-01"))
        def corrupt_column(name,column,value,row=0):
            def change(d):
                d.loc[row,column]=value
                return d
            self.edit(name,change)
        def ordinary_prior():
            d=pd.read_csv(self.bundle/"predictions.csv")
            idx=d.index[d.rule=="ordinary"][0]
            corrupt_column("predictions.csv","train_prior_flat",.999,idx)
        def inner_selection():
            d=pd.read_csv(self.bundle/"additive_tuning.csv")
            idx=d.index[d.C==10][0]
            corrupt_column("additive_tuning.csv","inner_log_loss",0.,idx)
        def knots():
            d=pd.read_csv(self.bundle/"additive_knots.csv")
            k=json.loads(d.loc[0,"spline_knots"]);k[0]+=.2
            corrupt_column("additive_knots.csv","spline_knots",json.dumps(k))
        def imputation():
            d=pd.read_csv(self.bundle/"fitting_audit.csv")
            idx=d.index[d.model=="B_common_flags_values"][0]
            corrupt_column("fitting_audit.csv","median_F02",999.,idx)
        mutations = [
            ("missing_complete_evaluation_group",drop_group),
            ("empty_all_fit_audits",lambda:self.edit("fitting_audit.csv",lambda d:d.iloc[:0])),
            ("duplicated_fit_audit",lambda:self.edit("fitting_audit.csv",lambda d:pd.concat([d,d.iloc[:1]],ignore_index=True))),
            ("wrong_task",change_task), ("wrong_date",change_date),
            ("wrong_ordinary_training_prior",ordinary_prior),
            ("wrong_held",lambda:corrupt_column("predictions.csv","held","2021-07-15")),
            ("wrong_selected_C",inner_selection), ("wrong_spline_knots",knots),
            ("wrong_training_median",imputation),
            ("wrong_preprocessing_scale",lambda:corrupt_column("additive_coefficients.csv","basis_scale",2.)),
            ("wrong_precision_score",lambda:corrupt_column("scores.csv","tv_precision",.999)),
            ("missing_calibration_bin",lambda:self.edit("calibration.csv",lambda d:d.iloc[1:])),
            ("wrong_beat_measurement",lambda:corrupt_column("beat_pairs.csv","PulseRate",999.)),
        ]
        for name, mutate in mutations:
            with self.subTest(name=name):
                self.reset_payload();mutate();self.reseal()
                with self.assertRaises(ValueError):
                    verify(self.data,self.bundle,staging=True,write=False)

    def test_unsealed_changes_and_missing_manifest_are_rejected(self):
        with (self.bundle/"scores.csv").open("a",encoding="utf-8") as stream:
            stream.write("corruption\n")
        with self.assertRaises(ValueError):
            verify(self.data,self.bundle,staging=True,write=False)
        (self.bundle/artifacts.MANIFEST).unlink()
        with self.assertRaises(ValueError):
            verify(self.data,self.bundle,staging=True,write=False)

    def test_failure_invalidates_previous_pass(self):
        result=verify(self.data,self.bundle,staging=True,write=False)
        artifacts.complete_run(self.container,self.bundle,result)
        with (self.bundle/"scores.csv").open("a",encoding="utf-8") as stream:
            stream.write("corruption\n")
        with self.assertRaises(ValueError):
            verify(self.data,self.container)
        failed=json.loads((self.bundle/artifacts.VERIFICATION).read_text(encoding="utf-8"))
        self.assertFalse(failed["passed"])

    def test_read_only_failure_leaves_no_verification_file(self):
        self.edit("fitting_audit.csv",lambda d:d.iloc[:0]);self.reseal()
        with self.assertRaises(ValueError):
            verify(self.data,self.bundle,staging=True,write=False)
        self.assertFalse((self.bundle/artifacts.VERIFICATION).exists())

    def test_invalid_pointer_does_not_write_a_fallback(self):
        artifacts.atomic_json(self.container/artifacts.POINTER,{"run_id":"bad","path":"../elsewhere"})
        with patch.object(artifacts,"invalidate_verification") as invalidate:
            with self.assertRaises(ValueError):
                verify(self.data,self.container)
            invalidate.assert_not_called()

    def test_contract_checks_survive_python_optimized_mode(self):
        self.edit("fitting_audit.csv",lambda d:d.iloc[:0]);self.reseal()
        source=self.container/"source_fixture.csv";self.data.to_csv(source,index=False)
        script=("import pandas as pd; from pathlib import Path; "
                "from q1.research.verify import verify; "
                f"verify(pd.read_csv({str(source)!r}),Path({str(self.bundle)!r}),staging=True,write=False)")
        result=subprocess.run([sys.executable,"-O","-c",script],cwd=REPO,capture_output=True,text=True)
        self.assertNotEqual(result.returncode,0)
        self.assertIn("Missing fit audits",result.stderr)


if __name__=="__main__":
    unittest.main()
