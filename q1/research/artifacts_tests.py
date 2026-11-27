"""Lifecycle regressions: failed runs never replace a verified current run."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

from q1.data import SOURCE_SHA256, load_data
from . import artifacts

REPO = Path(__file__).resolve().parents[2]
ARCHIVE = REPO / "results/q1/research"


def source_path():
    if os.environ.get("Q1_RESEARCH_DATA"):
        candidates = [Path(os.environ["Q1_RESEARCH_DATA"])]
    else:
        candidates = list(REPO.parent.glob("2026*/**/Data01_AfricanPenguins_seasurface_calls_acoustics.csv"))
    for path in candidates:
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == SOURCE_SHA256:
            return path
    raise unittest.SkipTest("Set Q1_RESEARCH_DATA to original Data01 to run lifecycle integration tests.")


def make_fixture(container):
    metadata = json.loads((ARCHIVE / "run_manifest.json").read_text(encoding="utf-8"))
    metadata["plots_requested"] = False
    bundle = artifacts.begin_run(container, metadata)
    for name in artifacts.REQUIRED_NUMERIC:
        shutil.copyfile(ARCHIVE / name, bundle / name)
    artifacts.seal_run(bundle)
    return bundle


class ArtifactLifecycleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = source_path()
        cls.data = load_data(cls.source)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="q1-run-tests-")
        self.container = Path(self.temporary.name).resolve()
        if not self.container.is_relative_to(Path(tempfile.gettempdir()).resolve()):
            raise RuntimeError("Unexpected temporary test location")

    def tearDown(self):
        self.temporary.cleanup()

    def publish_fixture(self):
        from .verify import verify
        bundle = make_fixture(self.container)
        result = verify(self.data, bundle, staging=True, write=False)
        artifacts.complete_run(self.container, bundle, result)
        return bundle

    def test_success_publishes_a_complete_bound_run(self):
        from .verify import verify
        bundle = self.publish_fixture()
        self.assertEqual(artifacts.resolve_bundle(self.container), bundle)
        result = verify(self.data, self.container)
        self.assertTrue(result["passed"])
        saved = json.loads((bundle / artifacts.VERIFICATION).read_text(encoding="utf-8"))
        self.assertEqual(saved["run_id"], bundle.name)
        self.assertEqual(saved["manifest_sha256"], artifacts.sha256(bundle / artifacts.MANIFEST))

    def test_real_cues_then_training_failure_keeps_previous_current(self):
        from .__main__ import main
        from .verify import verify
        published = self.publish_fixture()
        pointer = (self.container / artifacts.POINTER).read_bytes()
        original = (published / "predictions.csv").read_bytes()
        argv = ["q1.research", "--data", str(self.source), "--out", str(self.container),
                "--skip-plots", "--bootstrap-draws", "100"]
        with patch.object(sys, "argv", argv), patch("q1.research.models.run", side_effect=RuntimeError("injected model failure")):
            with self.assertRaisesRegex(RuntimeError, "injected model failure"):
                main()
        self.assertEqual((self.container / artifacts.POINTER).read_bytes(), pointer)
        self.assertEqual((published / "predictions.csv").read_bytes(), original)
        failed = [p for p in (self.container / "runs").iterdir() if p != published]
        self.assertEqual(len(failed), 1)
        manifest = json.loads((failed[0] / artifacts.MANIFEST).read_text(encoding="utf-8"))
        self.assertEqual(manifest["status"], "failed")
        self.assertFalse((failed[0] / "predictions.csv").exists())
        with self.assertRaises(ValueError):
            verify(self.data, failed[0])
        self.assertFalse(json.loads((failed[0] / artifacts.VERIFICATION).read_text())["passed"])
        self.assertTrue(verify(self.data, self.container)["passed"])

    def test_integrity_failure_invalidates_old_pass(self):
        from .verify import verify
        bundle = self.publish_fixture()
        with (bundle / "scores.csv").open("a", encoding="utf-8") as stream:
            stream.write("corrupted payload\n")
        with self.assertRaises(ValueError):
            verify(self.data, self.container)
        self.assertFalse(json.loads((bundle / artifacts.VERIFICATION).read_text())["passed"])

    def test_unsealed_legacy_is_not_recertified(self):
        from .verify import verify
        shutil.copyfile(ARCHIVE / artifacts.MANIFEST, self.container / artifacts.MANIFEST)
        with self.assertRaisesRegex(ValueError, "Legacy unsealed"):
            verify(self.data, self.container)
        self.assertFalse(json.loads((self.container / artifacts.VERIFICATION).read_text())["passed"])

    def test_publication_requires_this_runs_semantic_verification(self):
        bundle = make_fixture(self.container)
        with self.assertRaises(ValueError):
            artifacts.complete_run(self.container, bundle, {"passed": True, "run_id": "another-run",
                                   "prediction_groups": 36, "training_boundary_records_checked": 357})
        self.assertFalse((self.container / artifacts.POINTER).exists())

    def test_lf_canonicalization_makes_seals_portable(self):
        bundle = make_fixture(self.container)
        for path in bundle.rglob("*"):
            if path.is_file() and path.suffix in artifacts.TEXT_SUFFIXES:
                self.assertNotIn(b"\r\n", path.read_bytes())
        self.assertEqual(artifacts.validate_manifest(bundle, allowed_statuses=("validating",))["status"], "validating")

    def test_bad_current_never_falls_back_to_legacy(self):
        self.publish_fixture()
        artifacts.atomic_json(self.container / artifacts.POINTER, {"run_id": "wrong", "path": "../outside"})
        with self.assertRaises(ValueError):
            artifacts.resolve_bundle(self.container)


if __name__ == "__main__":
    unittest.main()
