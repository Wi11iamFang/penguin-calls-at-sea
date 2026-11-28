"""Reproduce the fixed Q4 startup-opportunity and two-source uncertainty studies."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys


PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parents[1]
MANIFEST = PACKAGE / "reproduction.json"
VERSION = "q4-start-opportunity-package-v1"
SCRIPTS = ("opportunity/run.py", "opportunity/roi_probe.py", "uncertainty/study.py")
DATA_OUTPUTS = {
    "opportunity": (
        "targets.csv", "two_window_solutions.csv", "time_changes.csv", "video_counts.csv",
        "summary.json", "roi_probe.json",
    ),
    "uncertainty": (
        "complete_video_budgets.csv", "leave_one_shore_video.csv", "leave_one_approach_track.csv",
        "track_event_counts.csv", "two_source_bootstrap.csv", "bootstrap_summary.csv",
        "short_video_raw_denominators.csv", "short_video_enrollment.csv", "summary.json",
    ),
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def inputs():
    paths = [
        ROOT/"results/q4/shore_integration/shore/video_budgets.csv",
        ROOT/"results/q4/shore_integration/shore_boundaries.csv",
        ROOT/"results/q3/derived_events.csv",
        ROOT/"results/q3/joint_model.json",
        ROOT/"results/q3/acoustic_adaptation/joint_model.json",
        ROOT/"results/q3/conditional_followup/joint_model.json",
        ROOT/"results/q3/conditional_gate_trial/joint_model.json",
        ROOT/"results/q2/fusion/fitted_parameters.json",
        *sorted((ROOT/"q4/data/noise_stony_point").glob("DataTable_analysis*.csv")),
    ]
    paths.extend(sorted((ROOT/"q4").glob("*.py")))
    paths.extend(sorted((ROOT/"q3").glob("*.py")))
    paths.extend(sorted((ROOT/"q2").rglob("*.py")))
    return {path.relative_to(ROOT).as_posix(): digest(path) for path in paths}


def expected_outputs():
    return [PACKAGE/folder/name for folder, names in DATA_OUTPUTS.items() for name in names]


def verify():
    record = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if record.get("version") != VERSION:
        raise ValueError("Unknown startup-opportunity package version.")
    for collection, root in (("input_sha256", ROOT), ("code_sha256", PACKAGE), ("output_sha256", PACKAGE)):
        for name, expected in record[collection].items():
            file = (root/name).resolve()
            if not file.is_relative_to(root) or digest(file) != expected:
                raise ValueError(f"Changed {collection}: {name}")
    print(f"Verified {len(record['output_sha256'])} study outputs and their frozen inputs.")


def run():
    before = inputs()
    for relative in SCRIPTS:
        subprocess.run([sys.executable, str(PACKAGE/relative)], cwd=ROOT, check=True)
    if before != inputs():
        raise RuntimeError("A source dependency changed while reproducing the studies.")
    record = {
        "version": VERSION,
        "scope": "Fixed Q4 operating criteria and models; opportunity inversion and conditional uncertainty.",
        "inputs_unchanged": True,
        "input_sha256": before,
        "code_sha256": {name: digest(PACKAGE/name) for name in (*SCRIPTS, "reproduce.py")},
        "output_sha256": {file.relative_to(PACKAGE).as_posix(): digest(file) for file in expected_outputs()},
        "numerical_notes": {
            "target_m": "Read at full precision from the registered continuous Q4 boundary.",
            "opportunity_radius": "Continuous signed-root interval verification.",
            "roi_bootstrap_radius": "1-cm running-minimum grid interpolation; point radii cross-checked within 0.001 m.",
            "independent_units": "18 complete shore videos and 28 sea natural tracks, including tracks with no approach.",
            "fitted_new_model_parameters": 0,
        },
    }
    MANIFEST.write_text(json.dumps(record, ensure_ascii=False, indent=2)+"\n", encoding="utf-8", newline="\n")
    verify()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Check stored output and dependency hashes.")
    args = parser.parse_args()
    (verify if args.verify else run)()
