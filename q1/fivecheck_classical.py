"""Date-nested acoustic classification adopted from Zeta-li's fivecheck branch.

Source: Zeta-li/penguin-calls-at-sea, v5/第五版实验/classical.py, commit
bcf258a9a275dcfa20fe09f28d15f8ea1c6b1697. See
https://github.com/Zeta-li/penguin-calls-at-sea/tree/bcf258a9a275dcfa20fe09f28d15f8ea1c6b1697/v5

The feature representations, kernel and tree candidates, decision rules, inner
ranking and outer splits retain that implementation. infer_classical adapts
the inputs/outputs to this repository and removes the upstream storage paths.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import GroupKFold

from .data import CLASSES, FEATURES

NAMES = np.array(CLASSES)
FIELDS = list(FEATURES)
PROB = [f"p_{name}" for name in NAMES]
PRIOR = [f"train_prior_{name}" for name in NAMES]
RULES = ("ordinary", "balanced")
SEED = 20261126


@dataclass(frozen=True)
class Candidate:
    """Parameter is Gaussian bandwidth for kernel, leaf size for trees."""
    family: str
    representation: str
    parameter: float

    @property
    def key(self):
        return f"{self.family}_{self.representation}_{self.parameter:g}"


CANDIDATES = [
    Candidate(family, representation, value)
    for family, settings in [("kernel", (.35, .65, 1.)), ("trees", (2, 5, 10))]
    for representation in ("common", "acoustic")
    for value in settings
]

RESTRICTIONS = {
    "classical_nested": lambda model, rule: True,
    "common_six_only": lambda model, rule: model.representation == "common",
    "ordinary_decision_only": lambda model, rule: rule == "ordinary",
    "kernel_only": lambda model, rule: model.family == "kernel",
    "trees_only": lambda model, rule: model.family == "trees",
}


def extract(data):
    """All functions are pointwise in a single recording; frequencies use Hz."""
    raw = data[FIELDS].to_numpy(dtype=float)
    assert raw.shape[1] == 6 and np.all(np.isfinite(raw)) and np.min(raw) > 0
    _, f0, peak, q25, q50, q75 = raw.T
    assert np.all((q25 <= q50) & (q50 <= q75))
    log_six = np.log(raw)
    width = np.maximum(q75-q25, 1.)
    ratio = peak/f0
    extra = np.column_stack([np.log(ratio), np.abs(ratio-np.rint(ratio)),
                             np.log(q75/q25), np.log(q50/f0),
                             (q50-q25)/width, (peak-q25)/width])
    return {"common": log_six, "acoustic": np.column_stack((log_six, extra))}


def class_prior(y):
    counts = np.bincount(y, minlength=3)
    assert (counts > 0).all()
    return counts/len(y)


def predict_candidate(config, X, y, train, test):
    x = X[config.representation]
    prior = class_prior(y[train])
    if config.family == "kernel":
        center = x[train].mean(axis=0)
        scale = x[train].std(axis=0)
        scale[scale == 0] = 1.
        v = (x[train]-center)/scale
        q = (x[test]-center)/scale
        dist = cdist(q, v, metric="sqeuclidean")/v.shape[1]
        weights = np.exp(-dist/(2*config.parameter**2))
        counts = weights @ np.eye(3)[y[train]] + 2*prior
        return counts/counts.sum(axis=1, keepdims=True)
    model = ExtraTreesClassifier(n_estimators=128, min_samples_leaf=int(config.parameter),
                                 max_features=1., random_state=SEED, n_jobs=1)
    model.fit(x[train], y[train])
    assert np.array_equal(model.classes_, np.arange(3))
    return .98*model.predict_proba(x[test]) + .02*prior


def decisions(p, ratio_prior, rule):
    return (p/ratio_prior if rule == "balanced" else p).argmax(axis=1)


def scores(y, p, pred):
    recall = [(pred[y == k] == k).mean() for k in range(3)]
    loss = -np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1.))
    return [np.mean(recall), loss.mean(), (y == pred).mean(), *recall]


def validate_outer(X, y, dates, *, chronological=False):
    predictions, tuning, selections, splits = [], [], [], []
    dates_unique = np.unique(dates)
    if chronological:
        latest_year = max(d[:4] for d in dates_unique)
        last = np.array([d[:4] == latest_year for d in dates])
        outer_splits = [(latest_year, np.flatnonzero(~last), np.flatnonzero(last))]
    else:
        outer_splits = [(day, np.flatnonzero(dates != day), np.flatnonzero(dates == day))
                        for day in dates_unique]
    for outer, (held, train, test) in enumerate(outer_splits, start=1):
        selected_prior = class_prior(y[train])
        inner_splits = list(GroupKFold(4).split(train, y[train], dates[train]))
        val_prior = np.zeros((len(train), 3))
        seen = np.zeros(len(train), dtype=int)
        for inner, (sub, val) in enumerate(inner_splits, start=1):
            assert not set(dates[train[sub]]) & set(dates[train[val]])
            seen[val] += 1
            val_prior[val] = class_prior(y[train[sub]])
            splits.extend((outer, held, inner, int(i+1), dates[i]) for i in train[val])
        assert np.all(seen == 1)
        ranking = []
        for cfg in CANDIDATES:
            inner_p = np.empty((len(train), 3))
            for sub, val in inner_splits:
                inner_p[val] = predict_candidate(cfg, X, y, train[sub], train[val])
            for rule in RULES:
                pred = decisions(inner_p, val_prior, rule)
                ba, ll = scores(y[train], inner_p, pred)[:2]
                ranking.append((cfg, rule, ba, ll))
                tuning.append((outer, held, cfg.key, cfg.family, cfg.representation,
                               cfg.parameter, rule, ba, ll, len(train)))
        # Stable sort preserves the preregistered order for tied validation scores.
        ranking.sort(key=lambda r: (-round(r[2], 12), r[3]))
        pred_by_cfg = {}
        for method, allowed in RESTRICTIONS.items():
            cfg, rule, ba, ll = next(row for row in ranking if allowed(row[0], row[1]))
            if cfg not in pred_by_cfg:
                pred_by_cfg[cfg] = predict_candidate(cfg, X, y, train, test)
            p = pred_by_cfg[cfg]
            label = decisions(p, selected_prior, rule)
            selections.append((outer, held, method, cfg.key, rule, ba, ll, len(train), len(test)))
            for i, prob, chosen in zip(test, p, label):
                predictions.append((i+1, dates[i], NAMES[y[i]], method, *prob, NAMES[chosen],
                                    *selected_prior, cfg.key, rule, outer))
        # The training class-prior baseline makes ordinary prior-only decisions.
        for i in test:
            predictions.append((i+1, dates[i], NAMES[y[i]], "train_prior", *selected_prior,
                                NAMES[selected_prior.argmax()], *selected_prior, "prior", "ordinary", outer))
    oof = pd.DataFrame(predictions, columns=["row", "date", "actual", "method", *PROB,
                       "decision", *PRIOR, "candidate", "decision_rule", "fold"])
    tune = pd.DataFrame(tuning, columns=["fold", "held_date", "candidate", "family",
                        "representation", "parameter", "decision_rule", "inner_balanced_accuracy",
                        "inner_log_loss", "n_train"])
    selected = pd.DataFrame(selections, columns=["fold", "held_date", "method", "candidate",
                            "decision_rule", "inner_balanced_accuracy", "inner_log_loss", "n_train", "n_test"])
    inner = pd.DataFrame(splits, columns=["fold", "held_date", "inner_fold", "validation_row", "validation_date"])
    return oof, tune, selected, inner


def infer_classical(data: pd.DataFrame):
    """Return daily predictions, year-forward predictions and six audit tables.

    Input is Data01 as read by q1.data.load_data. In both returned prediction
    tables, row is the one-based source record. The probability columns predict
    class frequencies; decision also accounts for the selected decision rule.
    Audit table keys: daily_inner, daily_selection, daily_splits, year_inner,
    year_selection and year_splits.
    """
    if "row_id" in data:
        data = data.sort_values("row_id")
        np.testing.assert_array_equal(data.row_id, np.arange(1, len(data) + 1))
    dates = pd.to_datetime(data.Date, format="%d/%m/%Y").dt.strftime("%Y-%m-%d").to_numpy()
    labels = pd.Categorical(data.CallType, categories=NAMES).codes.astype(int)
    if len(labels) != 108 or len(np.unique(dates)) != 16 or (labels < 0).any():
        raise ValueError("Expected all 108 original Data01 recordings and 16 dates")
    views = extract(data)
    daily, daily_inner, daily_selection, daily_splits = validate_outer(views, labels, dates)
    year, year_inner, year_selection, year_splits = validate_outer(
        views, labels, dates, chronological=True
    )
    audits = {
        "daily_inner": daily_inner, "daily_selection": daily_selection, "daily_splits": daily_splits,
        "year_inner": year_inner, "year_selection": year_selection, "year_splits": year_splits,
    }
    return daily, year, audits
