"""Reproduce the fixed dual-view and our two-stage Q1 comparison methods.

Dual-view design, fold protocol and frozen raw/augmented probability archives:
Zeta-li/penguin-calls-at-sea, fivecheck @ bcf258a9a275dcfa20fe09f28d15f8ea1c6b1697,
v5/第五版实验/{foundation.py,temporal.py,inputs/}. The hard gate and probability
product are this project's comparators (q1/explore.py). Run this module directly
to check archived forecasts against a fresh CPU forward pass.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import CLASSES, FEATURES, SOURCE_SHA256, load_data

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "q1/assets/fivecheck"
LABELS = np.asarray(CLASSES)
P = ["p_" + c for c in CLASSES]


def _manifest():
    info = json.loads((ASSETS / "manifest.json").read_text(encoding="utf-8"))
    if info["data_sha256"] != SOURCE_SHA256:
        raise ValueError("Incompatible source data signature for frozen probabilities")
    for rel, expected in info["sha256"].items():
        if sha256((ROOT / rel).read_bytes().replace(b"\r\n", b"\n")).hexdigest() != expected:
            raise ValueError(f"Frozen comparison input differs from its signature: {rel}")
    return info


def _validate(p):
    if not (np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()):
        raise ValueError("Invalid class probability")
    np.testing.assert_allclose(p.sum(axis=1), 1, atol=2e-6, rtol=0)
    return p


def _folds(data, year):
    dates = pd.to_datetime(data.Date, format="%d/%m/%Y").dt.strftime("%Y-%m-%d").to_numpy()
    y = pd.Categorical(data.CallType, categories=CLASSES).codes
    if year:
        years = np.asarray([d[:4] for d in dates])
        np.testing.assert_array_equal(np.unique(years), ["2021", "2022"])
        splits = [(np.flatnonzero(years == "2021"), np.flatnonzero(years == "2022"))]
    else:
        splits = [(np.flatnonzero(dates != day), np.flatnonzero(dates == day)) for day in np.unique(dates)]
    ids = np.sort(np.concatenate([te for _, te in splits]))
    prior = np.full((len(data), 3), np.nan)
    for tr, te in splits:
        prior[te] = np.bincount(y[tr], minlength=3) / len(tr)
    if not (prior[ids] > 0).all():
        raise ValueError("A training fold lacks one of the three call types")
    keys = pd.DataFrame({"row": data.row_id.to_numpy()[ids], "date": dates[ids], "actual": LABELS[y[ids]]})
    return splits, ids, keys, prior[ids], y


def _archived_inputs(keys, year):
    csv = "q1t_held_probabilities.csv" if year else "q1f_held_probabilities.csv"
    z = pd.read_csv(ASSETS / csv).sort_values("row")
    np.testing.assert_array_equal(z.row, keys.row)
    np.testing.assert_array_equal(z["date" if year else "held_date"], keys.date)
    np.testing.assert_array_equal(z.actual, pd.Categorical(keys.actual, categories=CLASSES).codes)
    if not year:
        _, fold = np.unique(keys.date, return_inverse=True)
        np.testing.assert_array_equal(z.fold, fold + 1)
    raw, augmented = [_validate(z[[f"{view}_{c}" for c in CLASSES]].to_numpy()) for view in ("raw", "augmented")]

    if year:
        own = pd.read_csv(ASSETS.parent / "our_temporal_binary.csv").sort_values("row")
        np.testing.assert_array_equal(own[["row","date","actual"]], keys)
        gate, p_tv = own.gate_tv.to_numpy(), own.six_p_tv.to_numpy()
    else:
        own = pd.read_csv(ROOT / "results/q1/exploration/specialist_trace.csv").sort_values("row_id")
        original = pd.read_csv(ROOT / "results/q1/foundation/oof_TabICLv2.csv").sort_values("row_id")
        for table in (own, original):
            np.testing.assert_array_equal(table.row_id, keys.row)
            np.testing.assert_array_equal(pd.to_datetime(table.Date, format="%d/%m/%Y").dt.strftime("%Y-%m-%d"), keys.date)
            np.testing.assert_array_equal(table.actual, keys.actual)
        gate, p_tv = own.gate_tv.to_numpy(), original.p_tv.to_numpy()
        np.testing.assert_array_equal(gate, original.prediction.eq("tv"))
    np.testing.assert_array_equal(gate, raw.argmax(axis=1) == 2)
    binary = _validate(own[["binary_p_flat","binary_p_mod"]].to_numpy())
    return raw, augmented, gate, p_tv, binary


def _views(data):
    raw = data[list(FEATURES)].to_numpy(dtype=float)
    _, f0, peak, low, middle, high = raw.T
    width, ratio = high - low, peak / f0
    if (raw <= 0).any() or (width <= 0).any():
        raise ValueError("Dual-view features require positive measures and spectral IQR")
    augmented = np.column_stack((raw, np.log2(ratio), np.log2(middle / f0), width / middle,
                                 np.abs(ratio - np.maximum(1, np.rint(ratio))),
                                 (high + low - 2 * middle) / width, (peak - middle) / width))
    return raw, augmented, np.column_stack((raw, width, ratio))


def _methods(keys, priors, raw, augmented, gate, own_tv, binary):
    rows = []

    def add(name, predicted, prob=None):
        table = keys.assign(method=name, decision=LABELS[predicted])
        table[P] = prob if prob is not None else np.full((len(keys), 3), np.nan)
        rows.append(table)

    for name, prob in (("raw", raw), ("augmented", augmented), ("blend", 0.5 * (raw + augmented))):
        add(name + "_empirical", prob.argmax(axis=1), prob)
        add(name + "_balanced", (prob / priors).argmax(axis=1), prob)
    add("our_hard_gate_specialist", np.where(gate, 2, binary.argmax(axis=1)))
    binary = binary / binary.sum(axis=1, keepdims=True)
    soft = _validate(np.column_stack(((1 - own_tv[:, None]) * binary, own_tv)))
    add("our_probability_product", soft.argmax(axis=1), soft)
    return pd.concat(rows, ignore_index=True)


def infer_comparators(data):
    """Return (date-held-out, year-forward) long prediction tables from checked archives."""
    _manifest()
    tables = []
    for year in (False, True):
        _, _, keys, priors, _ = _folds(data, year)
        frame = _methods(keys, priors, *_archived_inputs(keys, year))
        # Upstream's chronological comparison reports only raw and blend views.
        if year:
            frame = frame[~frame.method.str.startswith("augmented_")].reset_index(drop=True)
        tables.append(frame)
    return tuple(tables)


def verify_forward(data, cache):
    """Replay both views and the binary specialist on CPU; check labels and float drift."""
    import torch
    from .foundation import ASSETS as WEIGHTS, SEED, TAB_FILE, asset, predict_tabicl

    info = _manifest()
    if info["weight_sha256"] != WEIGHTS[TAB_FILE][1]:
        raise ValueError("Frozen comparison and checkpoint manifests differ")
    checkpoint = asset(Path(cache).resolve(), TAB_FILE, "https://huggingface.co", offline=True)
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    views = _views(data)
    report = {}
    for year in (False, True):
        splits, ids, keys, priors, y = _folds(data, year)
        fresh = [np.full((len(data), k), np.nan) for k in (3,3,2)]
        for train, test in splits:
            for idx, x in enumerate(views):
                fit = train[y[train] != 2] if idx == 2 else train
                fresh[idx][test] = predict_tabicl(checkpoint, x[fit], y[fit], x[test])
        raw, aug, binary = [_validate(pred[ids]) for pred in fresh]
        a_raw, a_aug, gate, tv, a_binary = _archived_inputs(keys, year)
        reference = _methods(keys, priors, a_raw, a_aug, gate, tv, a_binary)
        current = _methods(keys, priors, raw, aug, raw.argmax(axis=1) == 2, raw[:, 2], binary)
        changed = reference.decision.ne(current.decision)
        delta = np.array([np.abs(raw-a_raw).max(), np.abs(aug-a_aug).max(), np.abs(binary-a_binary).max(),
                          np.abs(raw[:, 2]-tv).max()])
        report["forward_year" if year else "held_date"] = {
            "rows": len(keys), "folds": len(splits), "decision_changes": int(changed.sum()),
            "max_abs_probability_error": float(delta.max()),
        }
        if changed.any() or delta.max() > 3e-5:
            raise ValueError(f"CPU forward differs materially from frozen inputs: {report}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--report", type=Path, help="Optional JSON output for CPU verification.")
    args = parser.parse_args()
    result = verify_forward(load_data(args.data), args.cache)
    content = json.dumps(result, indent=2) + "\n"
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(content, encoding="utf-8")
    print(content)
