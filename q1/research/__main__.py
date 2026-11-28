"""Run the frozen three-task Q1 study; original data and prior results stay read-only."""
import argparse
import hashlib
import json
import platform
import wave
from importlib.metadata import version
from pathlib import Path

import numpy as np

from q1.data import FEATURES, SOURCE_SHA256, load_data
from . import artifacts


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def audio_inventory(directory):
    files = []
    for p in sorted(directory.glob("*.wav")):
        with wave.open(str(p), "rb") as audio:
            files.append({"file": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                          "frames": audio.getnframes(), "sample_rate": audio.getframerate(),
                          "channels": audio.getnchannels(),
                          "seconds": audio.getnframes() / audio.getframerate()})
    return {"task": "C_raw_audio_recognition", "status": "not_evaluable",
            "examples_found": len(files), "files": files,
            "record_level_audio_mapping_available": False,
            "classifier_or_llm_listening_run": False,
            "accuracy": None,
            "missing_evidence": ["Original audio mapped to the 108 Data01 rows",
                                 "Independent blind reference labels and validated audio rater"],
            "scope": "Inventory of provided examples, not an audio classifier evaluation."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--audio-dir", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results/q1/research"),
                        help="Result container; verified runs are published via CURRENT.json.")
    parser.add_argument("--bootstrap-draws", type=int, default=2000)
    parser.add_argument("--skip-plots", action="store_true")
    args = parser.parse_args(argv)
    if args.bootstrap_draws < 100:
        parser.error("At least 100 bootstrap draws are required (default 2000).")
    data = load_data(args.data)
    if not (data[list(FEATURES)] > 0).all().all():
        raise ValueError("Nonpositive common feature; no automatic repair is allowed.")
    if not ((data.Q25 <= data.Q50) & (data.Q50 <= data.Q75)).all():
        raise ValueError("Invalid spectral quartile ordering.")
    for col in ["F02", "PulseRate"]:
        observed = data[col].dropna().to_numpy()
        if not np.isfinite(observed).all() or not (observed > 0).all():
            raise ValueError(f"Invalid measured values in {col}; do not silently impute them.")
    if data.duplicated(subset=[c for c in data.columns if c != "row_id"]).any():
        raise ValueError("Duplicate source rows.")
    source_hash = hashlib.sha256(args.data.read_bytes()).hexdigest()
    protocol = Path(__file__).with_name("PROTOCOL.md")
    metadata = {
        "input_sha256": source_hash, "expected_input_sha256": SOURCE_SHA256,
        "input_filename": args.data.name, "recordings": len(data), "dates": data.Date.nunique(),
        "protocol_sha256": hashlib.sha256(protocol.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        "bootstrap_draws": args.bootstrap_draws, "python": platform.python_version(),
        "plots_requested": not args.skip_plots,
        "packages": {name: version(name) for name in ["numpy", "pandas", "scipy", "scikit-learn", "matplotlib"]},
        "source_code_sha256": {p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                               for p in sorted(Path(__file__).parent.glob("*.py"))},
        "source_hash_normalization": "LF newlines",
        "all_source_rows_preserved": True, "new_labels_created": False,
        "exploratory_existing_dates": True,
        "row_id": "1-based data row, excluding CSV header"}
    bundle = artifacts.begin_run(args.out, metadata)
    try:
        from . import cues, models
        from .verify import verify
        print(f"Running acoustic cue and beat checks: {bundle.name}", flush=True)
        cues.run(data.copy(), bundle, bootstrap_draws=args.bootstrap_draws)
        print("Running grouped three-class comparisons", flush=True)
        models.run(data.copy(), bundle, bootstrap_draws=args.bootstrap_draws)
        dump(bundle / "audio_readiness.json", audio_inventory(args.audio_dir or args.data.parent))
        # Figures record source hashes; normalize numeric text before rendering.
        artifacts.canonicalize_payload(bundle)
        if not args.skip_plots:
            from . import plots
            plots.run(bundle)
        if hashlib.sha256(args.data.read_bytes()).hexdigest() != source_hash:
            raise ValueError("Source data changed during the run.")
        artifacts.seal_run(bundle)
        result = verify(data, bundle, staging=True, write=False)
        artifacts.complete_run(args.out, bundle, result)
    except BaseException as exc:
        artifacts.mark_failed(bundle, exc)
        raise
    print(f"Completed and verified: {bundle.resolve()}", flush=True)


if __name__ == "__main__":
    main()
