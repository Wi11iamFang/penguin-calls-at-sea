"""Fit the adopted fivecheck selector and score both comparator families on matched rows."""

import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from .compare import score
from .data import CLASSES, SOURCE_SHA256

UPSTREAM = "https://github.com/Zeta-li/penguin-calls-at-sea"
REVISION = "bcf258a9a275dcfa20fe09f28d15f8ea1c6b1697"
PROB = [f"p_{label}" for label in CLASSES]
MAIN = "classical_nested"
CONTRASTS = ("blend_balanced", "our_probability_product", "our_hard_gate_specialist")


def reference_rows(data, temporal):
    frame = data[["row_id", "Date", "CallType"]].rename(
        columns={"row_id": "row", "Date": "date", "CallType": "actual"})
    frame["date"] = pd.to_datetime(frame.date, format="%d/%m/%Y").dt.strftime("%Y-%m-%d")
    if temporal:
        frame = frame.loc[frame.date.str.startswith(frame.date.max()[:4])]
    return frame.set_index("row").sort_index()


def evaluate(data, predictions, temporal):
    ref = reference_rows(data, temporal)
    dates, date_index = np.unique(ref.date, return_inverse=True)
    actual = pd.Categorical(ref.actual, categories=CLASSES).codes
    frames, confusions, scores = [], [], []
    daily_counts = {}
    for method, group in predictions.groupby("method", sort=False):
        rows = group.set_index("row", verify_integrity=True).sort_index()
        if (not rows.index.equals(ref.index) or not rows.date.equals(ref.date)
                or not rows.actual.equals(ref.actual) or not rows.decision.isin(CLASSES).all()):
            raise ValueError(f"Incorrect rows, labels or date alignment for {method}")
        pred = pd.Categorical(rows.decision, categories=CLASSES).codes
        cm = confusion_matrix(actual, pred, labels=np.arange(len(CLASSES)))
        # A prior-adjusted decision need not equal the argmax of the ordinary posterior.
        probabilities = rows[PROB].to_numpy(dtype=float)
        ll = None
        if method == "our_hard_gate_specialist":
            if not np.isnan(probabilities).all():
                raise ValueError("The two-stage hard decision has no three-class probability.")
        else:
            if (not np.isfinite(probabilities).all() or (probabilities < 0).any()
                    or (probabilities > 1).any()):
                raise ValueError(f"Invalid class probabilities for {method}")
            sums = probabilities.sum(axis=1)
            np.testing.assert_allclose(sums, 1., rtol=0, atol=2e-6)
            loss = -np.log(np.clip(probabilities[np.arange(len(rows)), actual] / sums, 1e-15, 1))
            ll = float(loss.mean())
        cube = np.zeros((len(dates), len(CLASSES), len(CLASSES)), dtype=int)
        np.add.at(cube, (date_index, actual, pred), 1)
        daily_counts[method] = cube
        n = cm.sum()
        tv = CLASSES.index("tv")
        n_called_tv = int(cm[:, tv].sum())
        scores.append({"method": method, "n": int(n), "correct": int(cm.trace()), **score(cm),
                       "log_loss": ll, "tv_correct": int(cm[tv,tv]), "tv_actual": int(cm[tv].sum()),
                       "tv_predicted": n_called_tv, "tv_recall": cm[tv,tv]/cm[tv].sum(),
                       "tv_precision": cm[tv,tv]/n_called_tv if n_called_tv else np.nan,
                       "mean_date_accuracy": (cube.trace(axis1=1,axis2=2)/cube.sum(axis=(1,2))).mean()})
        for label, counts in zip(CLASSES, cm):
            confusions.append({"method":method,"actual":label, **dict(zip(CLASSES, counts))})
        frames.append(rows.reset_index())
    missing = set((MAIN, *CONTRASTS)) - set(daily_counts)
    if missing:
        raise ValueError(f"Missing comparison methods: {missing}")
    return pd.concat(frames, ignore_index=True), pd.DataFrame(scores), pd.DataFrame(confusions), daily_counts


def paired_date_intervals(cubes):
    """Paired date resampling of fixed LODO predictions, following the upstream joint comparison."""
    main = cubes[MAIN]
    days = len(main)
    weights = np.random.default_rng(20261631).multinomial(days, np.full(days, 1/days), size=10000)
    valid = ((weights @ main.sum(axis=2)) > 0).all(axis=1)
    def metric_values(cube):
        totals = np.einsum("bd,dij->bij", weights[valid], cube)
        tp = totals.diagonal(axis1=1,axis2=2)
        return {"accuracy": tp.sum(axis=1)/totals.sum(axis=(1,2)),
                "balanced_accuracy": (tp/totals.sum(axis=2)).mean(axis=1),
                "macro_f1": (2*tp/(totals.sum(axis=1)+totals.sum(axis=2))).mean(axis=1)}
    baseline = metric_values(main)
    point = score(main.sum(0))
    rows = []
    for method in CONTRASTS:
        alternative = metric_values(cubes[method])
        other_point = score(cubes[method].sum(0))
        for metric, primary in baseline.items():
            lo, hi = np.quantile(primary-alternative[metric], [.025,.975])
            rows.append({"first":MAIN, "second":method, "metric":metric, "difference":point[metric]-other_point[metric],
                         "q025":lo,"q975":hi,"valid_draws":int(valid.sum())})
    return pd.DataFrame(rows)


def run(data, out):
    from .fivecheck_classical import infer_classical
    from .fivecheck_comparators import infer_comparators

    primary_days, primary_year, audit = infer_classical(data)
    compare_days, compare_year = infer_comparators(data)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, a, b in (("daily", primary_days, compare_days), ("year", primary_year, compare_year)):
        preds, perf, cms, cubes = evaluate(data, pd.concat([a,b],ignore_index=True), temporal=name=="year")
        preds.to_csv(out / f"{name}_predictions.csv",index=False)
        perf.to_csv(out / f"{name}_scores.csv",index=False)
        cms.to_csv(out / f"{name}_confusion.csv",index=False)
        if name=="daily":
            paired_date_intervals(cubes).to_csv(out / "daily_paired_intervals.csv",index=False)
    for name, frame in audit.items():
        frame.to_csv(out / f"{name}.csv",index=False)
    manifest = {"upstream":UPSTREAM,"revision":REVISION,"source_sha256":SOURCE_SHA256,
                "primary":MAIN,"inner_metric":"balanced_accuracy; ties resolved by unadjusted log_loss, then candidate order",
                "outer":"leave one entire recording date out","temporal":"earlier dates in 2021 train, all 2022 dates test",
                "classical":"fresh fit","tabicl":"archived date-held-out or year-held-out forecasts",
                "metric_labels":"saved decisions; log_loss from ordinary probabilities",
                "packages":{pkg:version(pkg) for pkg in ("numpy","pandas","scipy","scikit-learn")}}
    (out/"run.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
