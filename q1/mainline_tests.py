"""Routing and result identity checks for adoption of the Q1 paper mainline."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from q1.__main__ import main
from q1.selection import mainline, selected_results


class MainlineTests(unittest.TestCase):
    def test_default_entry_routes_to_current_research_and_declared_selection(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder)
            with patch("q1.research.__main__.main") as research, patch("q1.selection.selected_results", return_value={
                    "model": "A_full", "decision_rule": "balanced", "run_id": "test", "scores": []}) as selected, redirect_stdout(io.StringIO()):
                main(["--data", "original.csv", "--out", str(target), "--skip-plots"])
            research.assert_called_once_with(["--data", "original.csv", "--out", str(target / "research"),
                                              "--bootstrap-draws", "2000", "--skip-plots"])
            selected.assert_called_once_with(target / "research")

    def test_explicit_fivecheck_remains_a_historical_entry(self):
        data = pd.DataFrame({"Date": ["01/01/2021"]})
        with tempfile.TemporaryDirectory() as folder:
            with patch("q1.__main__.load_data", return_value=data), patch("q1.fivecheck.run") as old, patch("q1.research.__main__.main") as current:
                main(["--data", "original.csv", "--out", folder, "--stage", "fivecheck"])
            old.assert_called_once()
            current.assert_not_called()
            meta = json.loads((Path(folder) / "input_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["role"], "historical_control")

    def test_explicit_primary_forwards_audio_and_custom_draws(self):
        with patch("q1.research.__main__.main") as research, patch("q1.selection.selected_results", return_value={
                "model": "A_full", "decision_rule": "balanced", "run_id": "test", "scores": []}), redirect_stdout(io.StringIO()):
            main(["--data", "original.csv", "--stage", "primary", "--out", "other",
                  "--audio-dir", "audio", "--bootstrap-draws", "500"])
        research.assert_called_once_with(["--data", "original.csv", "--out", str(Path("other") / "research"),
                                          "--bootstrap-draws", "500", "--audio-dir", "audio"])

    def test_legacy_all_and_core_preserve_module_composition(self):
        data = pd.DataFrame({"Date": ["01/01/2021"]})
        for stage in ("all", "core"):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as folder:
                with patch("q1.__main__.load_data", return_value=data), patch("q1.statistics.run") as statistics, \
                     patch("q1.classifiers.run") as classical, patch("q1.fivecheck.run") as old, \
                     patch("q1.research.__main__.main") as current:
                    main(["--data", "original.csv", "--out", folder, "--stage", stage])
                statistics.assert_called_once()
                classical.assert_called_once()
                self.assertEqual(old.call_count, int(stage == "all"))
                current.assert_not_called()

    def test_declaration_selects_one_complete_existing_predictor(self):
        choice = mainline()
        self.assertEqual((choice["model"], choice["decision_rule"], choice["feature_dimension"]), ("A_full", "balanced", 12))
        root = Path(__file__).resolve().parents[1]
        result = selected_results(root / "results/q1/research")
        self.assertEqual(len(result["scores"]), 2)
        daily = next(s for s in result["scores"] if s["validation"] == "date_holdout")
        self.assertAlmostEqual(daily["accuracy"], 71/108)
        self.assertEqual(daily["tv_hits"], 13)


if __name__ == "__main__":
    unittest.main()
