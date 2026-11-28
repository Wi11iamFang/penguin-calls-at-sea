"""Run the adopted sevencheck-compatible Q1 mainline or an explicit legacy stage."""

import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path

from .data import DATA01, FEATURES, SOURCE_SHA256, load_data


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Original Data01 CSV.")
    parser.add_argument("--out", type=Path, default=Path("results/q1"), help="Q1 result root.")
    parser.add_argument("--stage", choices=("primary", "all", "core", "statistics", "classical", "fivecheck"),
                        default="primary", help="primary is current; all/core/classical/fivecheck retain historical semantics.")
    parser.add_argument("--audio-dir", type=Path, help="Optional provided WAV directory for the primary inventory.")
    parser.add_argument("--bootstrap-draws", type=int, default=2000)
    parser.add_argument("--skip-plots", action="store_true", help="Publish a numerical primary run without figures.")
    args = parser.parse_args(argv)
    if args.stage == "primary":
        from .research.__main__ import main as research_main
        from .selection import selected_results
        command = ["--data", str(args.data), "--out", str(args.out / "research"),
                   "--bootstrap-draws", str(args.bootstrap_draws)]
        if args.audio_dir is not None:
            command.extend(["--audio-dir", str(args.audio_dir)])
        if args.skip_plots:
            command.append("--skip-plots")
        research_main(command)
        result = selected_results(args.out / "research")
        print(json.dumps({"main_model": result["model"], "decision_rule": result["decision_rule"],
                          "run_id": result["run_id"], "scores": result["scores"]}, ensure_ascii=False, indent=2))
        return

    if args.audio_dir is not None or args.skip_plots or args.bootstrap_draws != 2000:
        parser.error("--audio-dir/--skip-plots/--bootstrap-draws apply only to --stage primary.")
    # Explicit historical entry points remain reproducible and never become the
    # adopted predictor merely because they were run more recently.
    data = load_data(args.data)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage in ("all", "core", "statistics"):
        from . import statistics
        output = args.out / "statistics"
        output.mkdir(exist_ok=True)
        statistics.run(data, output)
    if args.stage in ("all", "core", "classical"):
        from . import classifiers
        output = args.out / "classical"
        output.mkdir(exist_ok=True)
        classifiers.run(data, output)
    if args.stage in ("all", "fivecheck"):
        from . import fivecheck
        fivecheck.run(data, args.out / "fivecheck")
    manifest = {
        "source": f"https://zenodo.org/records/21376649/files/{DATA01}",
        "sha256": SOURCE_SHA256, "recordings": len(data), "dates": data.Date.nunique(),
        "features": FEATURES, "row_id": "1-based data record, excluding the CSV header",
        "stage": args.stage, "role": "descriptive_statistics" if args.stage == "statistics" else "historical_control",
        "python": platform.python_version(),
        "packages": {p: version(p) for p in ("numpy", "scipy", "pandas", "scikit-learn", "matplotlib")},
    }
    (args.out / "input_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
