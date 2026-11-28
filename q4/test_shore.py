"""Checks for evidence completeness, fixed comparisons and raw shore identity."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from .shore import DATA, HASHES, analyze, export


class ShoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables, cls.summary = analyze()

    def test_all_enrolled_individuals_and_groups_are_retained(self):
        people = self.tables["individual_evidence"]
        videos = self.tables["video_budgets"]
        self.assertEqual(len(people), 100)
        self.assertEqual(len(videos), 19)
        self.assertEqual(int(people.budget_observed.sum()), 67)
        self.assertEqual(int(videos.complete_budget.sum()), 18)
        self.assertEqual(int(people.loc[people.score4, "budget_observed"].sum()), 0)
        self.assertEqual(int(people.score4.sum()), 21)
        self.assertTrue(videos.loc[~videos.complete_budget, "lost_fraction"].isna().all())
        np.testing.assert_allclose(videos.loc[videos.complete_budget, "mixture_weight"], 1/18)
        self.assertEqual(float(videos.loc[~videos.complete_budget, "mixture_weight"].sum()), 0)

    def test_raw_phase_totals_and_activity_composition(self):
        totals = self.tables["scan_totals"].set_index("time")
        for phase, n in (("Pre_playback", 12), ("Playback", 14), ("Post_playback", 12)):
            self.assertEqual(totals.loc[phase, "min_scans"], n)
            self.assertEqual(totals.loc[phase, "max_scans"], n)
            self.assertEqual(totals.loc[phase, "observed_rows"], 67)
        shifts = self.tables["activity_shifts"]
        np.testing.assert_allclose(shifts.groupby("phase").difference_pp.sum(), 0, atol=1e-10)
        response = shifts[shifts.phase.eq("Playback")].set_index("behavior")
        self.assertAlmostEqual(response.loc["vigilance", "difference_pp"], 45.44863315696649)
        self.assertLess(response.loc["preening", "difference_pp"], 0)
        self.assertLess(response.loc["standing", "difference_pp"], 0)

    def test_complete_and_missing_budgets_are_separate_quantities(self):
        self.assertAlmostEqual(self.summary["pooled_lost_fraction"], .5490950738457031)
        np.testing.assert_allclose(self.summary["missing_completion_loss_bounds"],
                                   [.21464325515284535, .6590158500114559], atol=1e-12)
        self.assertTrue(self.summary["no_scan_timestamps"])
        self.assertEqual(self.summary["group_total_by_label"], {"t0":100, "t2":101, "t4":103, "t6":99})
        self.assertEqual(len(self.summary["label_conflicts"]), 1)
        self.assertEqual(self.summary["label_conflicts"][0]["video"], "GOPR0895")

    def test_scores_are_original_labels_and_net_group_changes(self):
        videos = self.tables["video_budgets"].set_index("video")
        row = videos.loc["GOPR0884"]
        np.testing.assert_array_equal(row[["group_t0","group_t2","group_t4","group_t6"]], [6,2,0,0])
        self.assertEqual(row.score4_n, 6)
        self.assertFalse(row.complete_budget)
        self.assertTrue((videos.loc[~videos.has_score4, "any_net_group_deficit"] == False).all())
        self.assertEqual(int(videos.loc[videos.has_score4, "any_net_group_deficit"].sum()), 4)
        self.assertEqual(int(videos.has_score4.sum()), 5)

    def test_fixed_leave_video_scores_are_reproducible(self):
        oof = self.tables["fixed_oof"]
        self.assertEqual(len(oof), 54)
        self.assertEqual(oof.video.nunique(), 18)
        self.assertTrue(oof.n_train_available.eq(17).all())
        self.assertTrue(oof.loc[oof.method.ne("noise_level_loss"), "n_train_used"].eq(17).all())
        self.assertEqual(set(oof.loc[oof.method.eq("noise_level_loss"), "n_train_used"]), {4, 5, 6})
        score = self.tables["fixed_scores"].set_index("method")
        self.assertAlmostEqual(score.loc["pooled_loss", "rmse"], .139072529648, places=10)
        self.assertAlmostEqual(score.loc["noise_level_loss", "rmse"], .144228177789, places=10)
        self.assertAlmostEqual(score.loc["baseline_affine", "rmse"], .146538, places=5)

    def test_export_keeps_complete_evidence_and_rejects_changed_raw_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "output"
            tables, summary = export(out)
            self.assertEqual(set(tables), set(self.tables))
            self.assertEqual(len(pd.read_csv(out / "individual_evidence.csv")), 100)
            self.assertEqual(list(summary["source_hashes"].values()), list(HASHES))
            source = Path(folder) / "input"
            source.mkdir()
            for original in DATA.glob("DataTable_analysis*.csv"):
                (source / original.name).write_bytes(original.read_bytes())
            bad = source / "DataTable_analysis1.csv"
            bad.write_bytes(bad.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "bytes differ"):
                analyze(source)


if __name__ == "__main__":
    unittest.main()
