"""Compare six common measures with two fixed acoustic derivations on identical date folds."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np

from .data import CLASSES, FEATURES, SOURCE_SHA256, load_data
from .enhanced_results import ENHANCED, ORIGINAL, PRIOR, PROBABILITY_COLUMNS, write_comparison
from .foundation import ASSETS, SEED, TAB_FILE, asset, held_date_predictions

NEW_FEATURES = ("spectral_iqr_hz", "peak_to_f01")


def add_features(data):
    """Derive a bandwidth and a frequency ratio independently for each recording."""
    if (data.F01 <= 0).any() or (data.Q25 > data.Q50).any() or (data.Q50 > data.Q75).any():
        raise ValueError("Expected positive F01 and ordered spectral quartiles.")
    features = data.assign(spectral_iqr_hz=data.Q75 - data.Q25, peak_to_f01=data.Fpeak / data.F01)
    if not np.isfinite(features[list(NEW_FEATURES)].to_numpy()).all():
        raise ValueError("Derived acoustic features are not finite.")
    return features


def date_prior(data):
    """Use the class frequencies on the other 15 dates for each held-out date."""
    rows = data[["row_id", "Date", "CallType"]].rename(columns={"CallType": "actual"}).copy()
    rows["model"] = PRIOR
    complete = rows.actual.value_counts().reindex(CLASSES, fill_value=0)
    for date, group in rows.groupby("Date"):
        training = complete - group.actual.value_counts().reindex(CLASSES, fill_value=0)
        if training.min() <= 0:
            raise ValueError(f"Missing training class when holding out {date}.")
        rows.loc[group.index, PROBABILITY_COLUMNS] = (training / training.sum()).to_numpy()
    rows["prediction"] = rows[PROBABILITY_COLUMNS].idxmax(axis=1).str.slice(2)
    return rows.sort_values("row_id")


def run(data, out, cache, device):
    import torch

    checkpoint = asset(cache.resolve(), TAB_FILE, "https://huggingface.co", offline=True)
    data = add_features(data)
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    accelerator = torch.device(device)
    if accelerator.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested, but unavailable in this Python environment.")
        if accelerator.index is not None and accelerator.index >= torch.cuda.device_count():
            raise ValueError(f"Invalid CUDA device {device}")
        # Stay in single precision for both variants, including matrix multiplication.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    timings = {}
    frames = {}
    for label, features in ((ORIGINAL, FEATURES), (ENHANCED, FEATURES + NEW_FEATURES)):
        print(f"{label}: running {data.Date.nunique()} date folds on {device}", flush=True)
        started = perf_counter()
        frames[label] = held_date_predictions(data, features, "TabICLv2", checkpoint, tabicl_device=device)
        if accelerator.type == "cuda":
            torch.cuda.synchronize(accelerator)
        timings[label] = round(perf_counter() - started, 3)
        frames[label]["model"] = label

    out.mkdir(parents=True, exist_ok=True)
    baseline = date_prior(data)
    result = write_comparison(data, out, frames[ORIGINAL], frames[ENHANCED], baseline)
    frames[ORIGINAL].to_csv(out / "oof_original.csv", index=False)
    frames[ENHANCED].to_csv(out / "oof_enhanced.csv", index=False)
    baseline.to_csv(out / "oof_train_prior.csv", index=False)
    manifest = {
        "dataset_sha256": SOURCE_SHA256,
        "checkpoint_url": ASSETS[TAB_FILE][0],
        "checkpoint_sha256": ASSETS[TAB_FILE][1],
        "versions": {name: version(name) for name in ("torch", "tabicl", "numpy", "pandas", "scikit-learn")},
        "device": device,
        "cuda_device_name": torch.cuda.get_device_name(accelerator) if accelerator.type == "cuda" else None,
        "random_seed": SEED,
        "ensemble_members": 4,
        "mixed_precision": False,
        "rows": len(data),
        "held_out_dates": data.Date.nunique(),
        "original_features": FEATURES,
        "derived_features": {"spectral_iqr_hz": "Q75 - Q25", "peak_to_f01": "Fpeak / F01"},
        "elapsed_seconds": timings,
    }
    (out / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Path to the original Data01 CSV.")
    parser.add_argument("--cache", type=Path, required=True, help="Directory with the pinned TabICLv2 checkpoint.")
    parser.add_argument("--out", type=Path, default=Path("results/q1/enhanced"))
    parser.add_argument("--device", default="cpu", help="cpu, cuda, or cuda:<index>. Both arms share it.")
    args = parser.parse_args()
    if args.device not in ("cpu", "cuda") and not (
        args.device.startswith("cuda:") and args.device[5:].isdigit()
    ):
        parser.error("--device must be cpu, cuda, or cuda:<index>")
    run(load_data(args.data), args.out, args.cache, args.device)


if __name__ == "__main__":
    main()
