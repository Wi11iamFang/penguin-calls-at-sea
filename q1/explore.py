"""Run the three fixed Q1 follow-up candidates on the original date holdouts."""

import argparse
import json
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import CLASSES, FEATURES, SOURCE_SHA256, load_data
from .enhanced import NEW_FEATURES, add_features, date_prior
from .foundation import ASSETS, SEED, TAB_FILE, asset, held_date_predictions, predict_tabicl

COMPACT = ("Duration", "F01", "Q50", *NEW_FEATURES)
QDA_SHRINKAGE = 0.5
PROBABILITY_COLUMNS = [f"p_{label}" for label in CLASSES]
KEYS = ["row_id", "Date", "actual"]
TV = CLASSES.index("tv")


def prediction_keys(data):
    return data[["row_id", "Date", "CallType"]].rename(columns={"CallType": "actual"}).copy()


def locked_references(data, directory):
    """Load compatible prior forecasts and verify their input identities."""
    manifest = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    if (
        manifest["dataset_sha256"] != SOURCE_SHA256
        or manifest["checkpoint_sha256"] != ASSETS[TAB_FILE][1]
        or manifest["device"] != "cpu"
        or manifest["ensemble_members"] != 4
        or manifest["random_seed"] != SEED
    ):
        raise ValueError("The references must come from the locked CPU TabICLv2 comparison.")
    original = pd.read_csv(directory / "oof_original.csv").sort_values("row_id").reset_index(drop=True)
    enhanced = pd.read_csv(directory / "oof_enhanced.csv").sort_values("row_id").reset_index(drop=True)
    reference = prediction_keys(data)
    for frame in (original, enhanced):
        np.testing.assert_array_equal(frame[KEYS].to_numpy(), reference[KEYS].to_numpy())
        values = frame[PROBABILITY_COLUMNS].to_numpy()
        if not (np.isfinite(values).all() and (values >= 0).all() and (values <= 1).all()):
            raise ValueError("Invalid probability in the frozen references.")
        np.testing.assert_allclose(values.sum(axis=1), 1, rtol=0, atol=2e-6)
        np.testing.assert_array_equal(frame.prediction.to_numpy(), np.asarray(CLASSES)[values.argmax(1)])
    return original, enhanced


def guarded_prediction(data, tv_gate, choices):
    rows = prediction_keys(data)
    rows["prediction"] = np.where(tv_gate, "tv", np.asarray(CLASSES[:2])[choices])
    np.testing.assert_array_equal(rows.prediction.eq("tv"), tv_gate)
    return rows


def date_folds(data):
    y = pd.Categorical(data.CallType, categories=CLASSES).codes
    dates = pd.to_datetime(data.Date, format="%d/%m/%Y")
    return y, list(LeaveOneGroupOut().split(data, y, groups=dates))


def binary_specialist(data, y, folds, gate, checkpoint):
    """Predict flat vs mod without using true labels to route any held-out recording."""
    x = data[list(FEATURES + NEW_FEATURES)].to_numpy()
    two_class = np.full((len(data), 2), np.nan)
    support = []
    for train, test in folds:
        in_training = train[y[train] != TV]
        np.testing.assert_array_equal(np.unique(y[in_training]), np.arange(2))
        two_class[test] = predict_tabicl(checkpoint, x[in_training], y[in_training], x[test])
        day = data.Date.iloc[test[0]]
        support.append({
            "Date": day, "test_calls": len(test), "test_gate_tv": int(gate[test].sum()),
            "binary_train_calls": len(in_training),
            "binary_train_flat": int((y[in_training] == 0).sum()),
            "binary_train_mod": int((y[in_training] == 1).sum()),
        })
    if not (np.isfinite(two_class).all() and (two_class >= 0).all() and (two_class <= 1).all()):
        raise ValueError("Invalid or incomplete specialist predictions.")
    np.testing.assert_allclose(two_class.sum(axis=1), 1, rtol=0, atol=2e-6)
    rows = guarded_prediction(data, gate, two_class.argmax(1))
    # These are probabilities conditional on the binary task, not three-class probabilities.
    trace = rows.copy().assign(
        gate_tv=gate, binary_p_flat=two_class[:, 0], binary_p_mod=two_class[:, 1]
    )
    return rows, trace, pd.DataFrame(support)


def regularized_qda(data, y, folds):
    """Evaluate one fixed class-specific covariance model on the original six measures."""
    x = data[list(FEATURES)].to_numpy()
    probabilities = np.full((len(x), len(CLASSES)), np.nan)
    for train, test in folds:
        model = make_pipeline(StandardScaler(), QuadraticDiscriminantAnalysis(reg_param=QDA_SHRINKAGE))
        model.fit(x[train], y[train])
        np.testing.assert_array_equal(model.classes_, np.arange(len(CLASSES)))
        probabilities[test] = model.predict_proba(x[test])
    rows = prediction_keys(data)
    rows[PROBABILITY_COLUMNS] = probabilities
    rows["prediction"] = np.asarray(CLASSES)[probabilities.argmax(1)]
    return rows


def protocol(directory):
    reference_files = ("run.json", "oof_original.csv", "oof_enhanced.csv")
    return {
        "data_sha256": SOURCE_SHA256,
        "checkpoint_sha256": ASSETS[TAB_FILE][1],
        "reference_hash_format": "SHA-256 with CRLF line endings normalized to LF",
        "reference_oof_files": {
            name: sha256((directory / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for name in reference_files
        },
        "device": "cpu",
        "tabicl_ensemble_members": 4,
        "seed": SEED,
        "primary_metric": "pooled out-of-date macro F1",
        "outer_split": "leave one complete Date out",
        "tuning": "fixed configurations, no parameter or threshold fit to outer predictions",
        "candidates": {
            "tv-gate-specialist": {"gate": "locked six-feature predictions", "binary_features": FEATURES + NEW_FEATURES},
            "compact-five": {"features": COMPACT},
            "regularized-qda": {"features": FEATURES, "reg_param": QDA_SHRINKAGE, "scaling": "train-fold only"},
        },
        "scope": "exploratory comparison on the original 16 dates after prior results were examined",
    }


def run(data, directory, cache, out):
    import torch

    data = add_features(data)
    original, enhanced = locked_references(data, directory)
    checkpoint = asset(cache.resolve(), TAB_FILE, "https://huggingface.co", offline=True)
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    out.mkdir(parents=True, exist_ok=True)
    config = protocol(directory)
    (out / "protocol.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    start = perf_counter()
    gate = original.prediction.eq("tv").to_numpy()
    hybrid = guarded_prediction(data, gate, enhanced[PROBABILITY_COLUMNS[:2]].to_numpy().argmax(1))
    y, folds = date_folds(data)
    print("Running eight-feature flat/mod specialist on 16 date folds", flush=True)
    specialist, trace, support = binary_specialist(data, y, folds, gate, checkpoint)
    print("Running the compact five-feature TabICLv2", flush=True)
    compact = held_date_predictions(data, COMPACT, "TabICLv2", checkpoint)
    print("Running one regularized QDA configuration", flush=True)
    qda = regularized_qda(data, y, folds)
    columns = ["row_id", "Date", "actual", "prediction"]
    variants = {
        "train-prior": date_prior(data),
        "TabICLv2-six": original,
        "TabICLv2-eight": enhanced,
        "hybrid-fixed": hybrid,
        "tv-gate-specialist": specialist,
        "compact-five": compact,
        "regularized-qda": qda,
    }
    rows = [
        frame.reindex(columns=columns + PROBABILITY_COLUMNS).assign(model=name)
        for name, frame in variants.items()
    ]
    pd.concat(rows, ignore_index=True).to_csv(out / "oof_predictions.csv", index=False)
    trace.to_csv(out / "specialist_trace.csv", index=False)
    support.to_csv(out / "specialist_fold_support.csv", index=False)
    from .exploration_results import write_report

    write_report(data, out, variants)
    manifest = {
        "elapsed_seconds": round(perf_counter() - start, 3),
        "software": {name: version(name) for name in ("torch", "tabicl", "numpy", "pandas", "scikit-learn")},
        "records": len(data),
        "test_dates": len(folds),
    }
    (out / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--references", type=Path, default=Path("results/q1/enhanced"))
    parser.add_argument("--out", type=Path, default=Path("results/q1/exploration"))
    args = parser.parse_args()
    run(load_data(args.data), args.references, args.cache, args.out)


if __name__ == "__main__":
    main()
