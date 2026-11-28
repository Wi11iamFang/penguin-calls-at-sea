"""Fixed joint-occurrence comparisons for the Q3 acoustic adaptation."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.metrics import average_precision_score, roc_auc_score

from .joint import CALLS, CONTEXTS, FEATURES, LAMBDAS, PAIRS, STATES, add_probs, design, folds

VERSION = "q3-acoustic-joint-v1"
METHODS = ("legacy", "compact", "free", "acoustic", "quadratic")
SELECTED = "acoustic"
VALIDATION_GROUPS = {"pair": "expID", "track": "pair_track"}
BEHAVIORS = ("heads", "vocal", "approach")
P_COLS = [f"p_{i:03b}" for i in range(8)]
KEYS = ["csv_line", "expID", "pair_track", "CallType", "Context", "Distance",
        "Npenguins", "VocalNcallsBefore"]
PAIR_NAMES = ("heads_vocal", "heads_approach", "vocal_approach")
A_CONTEXT = ("natural_searching", "natural_after")
A_EXTRAS = {
    "legacy": (),
    "compact": (),
    "free": tuple(f"{call}_log_distance_50" for call in CALLS[1:]),
    "acoustic": ("frozen_M7_equal_mean",),
    "quadratic": ("natural_log_distance_squared",),
}
BOOTSTRAP_DRAWS = 5000
SEED = 20261126


def feature_names(method):
    extras = () if method == "legacy" else A_CONTEXT + A_EXTRAS[method]
    return {"heads": tuple(FEATURES), "vocal": tuple(FEATURES),
            "approach": tuple(FEATURES) + extras}


def _raw_design(frame, method, frozen):
    if (not frame.CallType.isin(CALLS).all()
            or not frame.Context.isin(CONTEXTS).all()):
        raise ValueError("Unknown stimulus or context for joint occurrence.")
    numeric = frame[["Distance", "Npenguins", "VocalNcallsBefore"]].to_numpy(float)
    if (not np.isfinite(numeric).all() or np.any(numeric[:, :2] <= 0)
            or np.any(numeric[:, 2] < 0)):
        raise ValueError("Invalid joint occurrence covariates.")
    base = design(frame)
    if method == "legacy":
        return base, base, base
    natural = frame.CallType.ne("control").to_numpy()
    additions = [natural & frame.Context.eq(c).to_numpy() for c in CONTEXTS[1:]]
    distance = base[:, FEATURES.index("log_distance_50")]
    if method == "free":
        additions.extend(frame.CallType.eq(name).to_numpy() * distance for name in CALLS[1:])
    elif method == "quadratic":
        additions.append(natural * distance**2)
    elif method == "acoustic":
        parts = np.asarray(frozen.evaluate(frame), float)
        if (parts.shape != (len(frame), 3) or not np.isfinite(parts).all()
                or np.any(parts[natural] <= 0) or np.any(parts[natural] > 1)
                or np.any(parts[~natural] != 0)):
            raise ValueError("Invalid frozen M7 feature values.")
        additions.append(parts.mean(axis=1))
    return base, base, np.column_stack([base, *additions])


def _training_scaler(matrix, standardize):
    if not standardize:
        return np.zeros(matrix.shape[1]), np.ones(matrix.shape[1])
    center = np.zeros(matrix.shape[1])
    scale = np.ones(matrix.shape[1])
    center[1:] = matrix[:, 1:].mean(axis=0)
    sigma = matrix[:, 1:].std(axis=0, ddof=0)
    scale[1:] = np.where(sigma > 0, sigma, 1)
    transformed = (matrix[:, 1:] - center[1:]) / scale[1:]
    if (not np.allclose(transformed.mean(axis=0), 0, atol=2e-12, rtol=0)
            or not np.allclose(transformed.std(axis=0), (sigma > 0).astype(float),
                               atol=2e-12, rtol=0)):
        raise ValueError("Training-only scale check failed.")
    return center, scale


class AcousticJoint:
    """Three behavior scores and three pair terms fitted with one eight-cell likelihood."""

    def __init__(self, method, lam, frozen):
        if method not in METHODS:
            raise ValueError(f"Unknown fixed joint architecture: {method}")
        if not np.isfinite(lam) or lam not in LAMBDAS:
            raise ValueError("The joint-model ridge penalty must be in the fixed grid.")
        if method == "acoustic" and frozen is None:
            raise ValueError("The acoustic architecture requires the frozen M7 curves.")
        self.method = method
        self.lam = float(lam)
        self.frozen = frozen
        self.features = feature_names(method)
        self.standardize = method != "legacy"

    def fit(self, frame, y=None):
        values = frame.state_main if y is None else y
        states = np.asarray(values, int)
        if (states.shape != (len(frame),) or len(frame) == 0
                or not np.array_equal(states, values)
                or np.any((states < 0) | (states > 7))):
            raise ValueError("Expected one valid HVA state per training playback.")
        if set(states % 2) != {0, 1}:
            raise ValueError("Training fold needs both confirmed approach outcomes.")
        raw = _raw_design(frame, self.method, self.frozen)
        self.scalers = tuple(_training_scaler(matrix, self.standardize) for matrix in raw)
        matrices = tuple((matrix - center) / scale
                         for matrix, (center, scale) in zip(raw, self.scalers))
        sizes = [x.shape[1] for x in matrices]
        cuts = np.cumsum(sizes)
        penalty = np.concatenate([np.r_[.05, np.ones(k - 1)] for k in sizes]
                                 + [np.ones(3)])
        rows = np.arange(len(frame))

        def objective(theta):
            bh, bv, ba, associations = np.split(theta, cuts)
            tendencies = np.column_stack([x @ b for x, b in zip(matrices, (bh, bv, ba))])
            logits = tendencies @ STATES.T + PAIRS @ associations
            logp = logits - logsumexp(logits, axis=1, keepdims=True)
            residual = np.exp(logp)
            residual[rows, states] -= 1
            behavior_residual = residual @ STATES
            gradient = np.concatenate([x.T @ behavior_residual[:, j]
                                       for j, x in enumerate(matrices)]
                                      + [(residual @ PAIRS).sum(axis=0)])
            ridge = self.lam * penalty * theta
            return -logp[rows, states].sum() + .5 * ridge @ theta, gradient + ridge

        fitted = minimize(objective, np.zeros(sum(sizes) + 3), jac=True, method="L-BFGS-B",
                          options={"maxiter": 1800, "ftol": 1e-12, "gtol": 1e-7})
        if not fitted.success or not np.isfinite(fitted.x).all():
            raise RuntimeError(f"{self.method} joint fit failed: {fitted.message}")
        bh, bv, ba, self.associations = np.split(fitted.x, cuts)
        self.coefficients = (bh, bv, ba)
        self.n_train = len(frame)
        return self

    def logits(self, frame):
        raw = _raw_design(frame, self.method, self.frozen)
        scores = np.column_stack([
            ((matrix - center) / scale) @ coef
            for matrix, (center, scale), coef in zip(raw, self.scalers, self.coefficients)
        ])
        return scores @ STATES.T + PAIRS @ self.associations

    def predict(self, frame):
        logits = self.logits(frame)
        return np.exp(logits - logsumexp(logits, axis=1, keepdims=True))

    def distance_terms(self, call, context, Npenguins=8, VocalNcallsBefore=0):
        """State intercept, log(d/50) slope and coefficient multiplying raw F(d)."""
        if self.method != "acoustic":
            raise ValueError("Acoustic distance decomposition only supports the selected architecture.")
        frame = pd.DataFrame([{"CallType": call, "Context": context, "Distance": 50.,
                               "Npenguins": Npenguins, "VocalNcallsBefore": VocalNcallsBefore}])
        idx = FEATURES.index("log_distance_50")
        slopes = np.asarray([coef[idx] / scale[idx]
                             for coef, (_, scale) in zip(self.coefficients, self.scalers)]) @ STATES.T
        f_idx = self.features["approach"].index("frozen_M7_equal_mean")
        gamma = self.coefficients[2][f_idx] / self.scalers[2][1][f_idx]
        acoustic = STATES[:, 2] * gamma if call != "control" else np.zeros(8)
        cue_at_50 = self.frozen.evaluate(frame).mean()
        intercepts = self.logits(frame)[0] - acoustic * cue_at_50
        return intercepts, slopes, acoustic

    def to_record(self):
        return {
            "version": VERSION,
            "family": "bernoulli",
            "architecture": "pairwise_bernoulli_endpoint_specific",
            "states": "HVA, 000..111",
            "method": self.method,
            "lambda": self.lam,
            "n_train": self.n_train,
            "feature_names": {name: list(self.features[name]) for name in BEHAVIORS},
            "preprocessing": "training_only_population_sd" if self.standardize else "legacy_physical_scale",
            "endpoints": {
                name: {"mean": center.tolist(), "scale": scale.tolist(), "beta": beta.tolist()}
                for name, (center, scale), beta in zip(BEHAVIORS, self.scalers, self.coefficients)
            },
            "pair_names": list(PAIR_NAMES),
            "pair_coefficients": self.associations.tolist(),
            "penalty_weights": {"intercepts": .05, "slopes": 1., "pair_terms": 1.},
            "frozen_m7_sha256": self.frozen.source_hash if self.method == "acoustic" else None,
        }

    @classmethod
    def from_record(cls, record, frozen):
        if (record.get("version") != VERSION or record.get("family") != "bernoulli"
                or record.get("architecture") != "pairwise_bernoulli_endpoint_specific"
                or record.get("states") != "HVA, 000..111"
                or record.get("pair_names") != list(PAIR_NAMES)
                or record.get("penalty_weights") != {"intercepts": .05, "slopes": 1., "pair_terms": 1.}):
            raise ValueError("Unsupported joint occurrence model identity.")
        model = cls(record["method"], record["lambda"], frozen)
        expected_hash = frozen.source_hash if model.method == "acoustic" else None
        if record.get("frozen_m7_sha256") != expected_hash:
            raise ValueError("Frozen M7 bytes disagree with the joint model.")
        expected = {key: list(value) for key, value in model.features.items()}
        preprocessing = "training_only_population_sd" if model.standardize else "legacy_physical_scale"
        if (record.get("feature_names") != expected or record.get("preprocessing") != preprocessing
                or set(record.get("endpoints", {})) != set(BEHAVIORS)):
            raise ValueError("Unsupported joint feature order or preprocessing.")
        model.n_train = record.get("n_train")
        if not isinstance(model.n_train, int) or model.n_train < 1:
            raise ValueError("Missing joint training row count.")
        model.scalers, model.coefficients = [], []
        for name, names in expected.items():
            endpoint = record["endpoints"][name]
            center, scale, beta = [np.asarray(endpoint[key], float)
                                   for key in ("mean", "scale", "beta")]
            if (any(arr.shape != (len(names),) or not np.isfinite(arr).all()
                    for arr in (center, scale, beta)) or np.any(scale <= 0)
                    or center[0] != 0 or scale[0] != 1
                    or (not model.standardize and (np.any(center != 0) or np.any(scale != 1)))):
                raise ValueError(f"Invalid preprocessing or coefficients for {name}.")
            model.scalers.append((center, scale))
            model.coefficients.append(beta)
        model.associations = np.asarray(record["pair_coefficients"], float)
        if model.associations.shape != (3,) or not np.isfinite(model.associations).all():
            raise ValueError("Invalid pair association coefficients.")
        return model


def _check_split(data, train, test, group):
    for key in {group, "expID", "csv_line"}:
        if set(data.iloc[train][key]) & set(data.iloc[test][key]):
            raise ValueError(f"Grouped fit leaked held-out rows through {key}.")


def _record_scale(model, validation, outer_fold, inner_fold):
    return {
        "validation": validation, "model": model.method, "outer_fold": outer_fold,
        "inner_fold": inner_fold, "n_train": model.n_train,
        "preprocessing": "training_only_population_sd" if model.standardize else "legacy_physical_scale",
        "feature_names": json.dumps(model.features, separators=(",", ":")),
        "means": json.dumps([center.tolist() for center, _ in model.scalers], separators=(",", ":")),
        "scales": json.dumps([scale.tolist() for _, scale in model.scalers], separators=(",", ":")),
    }


def _tune(data, frozen, method, split_list, validation, outer_fold, scaling_rows, tuning_rows):
    natural = data.CallType.ne("control").to_numpy()
    if not natural.any():
        raise ValueError("Cannot select a penalty without natural-sound observations.")
    observed = data.a_flag.to_numpy()
    candidates = []
    for penalty in LAMBDAS:
        errors = np.full(len(data), np.nan)
        for inner, (train, test) in enumerate(split_list):
            model = AcousticJoint(method, penalty, frozen).fit(data.iloc[train])
            if penalty == LAMBDAS[0]:
                scaling_rows.append(_record_scale(model, validation, outer_fold, inner))
            approach = model.predict(data.iloc[test]) @ STATES[:, 2]
            errors[test] = (approach - observed[test])**2
        if not np.isfinite(errors).all():
            raise ValueError("Incomplete inner held-out predictions.")
        candidates.append((float(errors[natural].mean()), penalty))
    best = min(candidates)
    for candidate in candidates:
        score, penalty = candidate
        tuning_rows.append(dict(validation=validation, model=method, outer_fold=outer_fold,
                                lambda_value=penalty, natural_approach_brier=score,
                                n_natural=int(natural.sum()), selected=candidate == best))
    return best[1]


def _binary_log_loss(y, p):
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return -y * np.log(p) - (1 - y) * np.log1p(-p)


def _per_row_metrics(frame):
    event_states = frame.state.to_numpy(int)
    state_prob = frame[P_COLS].to_numpy()
    state_actual = np.eye(8)[event_states]
    score = {
        "joint_log_loss": -np.log(np.clip(state_prob[np.arange(len(frame)), event_states], 1e-15, 1)),
        "joint_brier": ((state_actual - state_prob)**2).sum(axis=1),
    }
    for i, endpoint in enumerate(BEHAVIORS):
        actual, probability = STATES[event_states, i], frame[f"p_{endpoint}"].to_numpy()
        score[f"{endpoint}_brier"] = (probability - actual)**2
        score[f"{endpoint}_log_loss"] = _binary_log_loss(actual, probability)
    return score


def _subsets(frame):
    return (
        ("all", frame),
        ("natural", frame.loc[frame.CallType.ne("control")]),
        ("control", frame.loc[frame.CallType.eq("control")]),
    )


def _comparison_tables(oof, draws):
    scores, calibration, contrasts = [], [], []
    for (validation, method), block in oof.groupby(["validation", "model"], sort=False):
        for subset, frame in _subsets(block):
            row = dict(validation=validation, model=method, subset=subset, n=len(frame),
                       n_pairs=frame.expID.nunique(), n_tracks=frame.pair_track.nunique())
            row.update({key: float(values.mean()) for key, values in _per_row_metrics(frame).items()})
            for i, endpoint in enumerate(BEHAVIORS):
                p, y = frame[f"p_{endpoint}"].to_numpy(), STATES[frame.state.to_numpy(int), i]
                row[f"{endpoint}_events"] = int(y.sum())
                row[f"{endpoint}_mean_probability"] = float(p.mean())
                row[f"{endpoint}_observed_rate"] = float(y.mean())
                row[f"{endpoint}_calibration_bias"] = float(p.mean() - y.mean())
                if endpoint == "approach":
                    both_classes = np.unique(y).size == 2
                    row["approach_average_precision"] = average_precision_score(y, p) if both_classes else np.nan
                    row["approach_roc_auc"] = roc_auc_score(y, p) if both_classes else np.nan
                buckets = np.minimum((p*5).astype(int), 4)
                for b in range(5):
                    take = buckets == b
                    calibration.append(dict(validation=validation, model=method, subset=subset,
                        endpoint=endpoint, bin=b, lower=b/5, upper=(b+1)/5,
                        n=int(take.sum()), events=int(y[take].sum()),
                        mean_probability=float(p[take].mean()) if take.any() else np.nan,
                        observed_rate=float(y[take].mean()) if take.any() else np.nan))
            scores.append(row)

    rng = np.random.default_rng(SEED)
    for validation, group in VALIDATION_GROUPS.items():
        block = oof.loc[oof.validation.eq(validation)]
        target = block.loc[block.model.eq(SELECTED)].sort_values("csv_line")
        for subset, frame in _subsets(target):
            if subset == "control":
                continue
            clusters, ids = np.unique(frame[group], return_inverse=True)
            weights = rng.multinomial(len(clusters), np.full(len(clusters), 1 / len(clusters)), size=draws)
            denominators = weights @ np.bincount(ids)
            actual_metrics = _per_row_metrics(frame)
            for reference in METHODS:
                if reference == SELECTED:
                    continue
                ref = block.loc[block.model.eq(reference)].set_index("csv_line").loc[frame.csv_line]
                if not np.array_equal(ref.state, frame.state) or not np.array_equal(ref.fold, frame.fold):
                    raise ValueError("Unmatched held-out comparisons.")
                differences = {
                    k: actual_metrics[k] - v for k, v in _per_row_metrics(ref).items()
                }
                for metric, diff in differences.items():
                    sums = np.bincount(ids, weights=diff, minlength=len(clusters))
                    low, high = np.quantile(weights @ sums / denominators, [.025, .975])
                    contrasts.append(dict(validation=validation, model=SELECTED, reference=reference,
                        subset=subset, metric=metric, difference=float(diff.mean()),
                        lower_95=float(low), upper_95=float(high), n=len(frame), clusters=len(clusters),
                        cluster_key=group, replicates=draws,
                        interval_scope="paired_fixed_oof_cluster_composition"))
    return pd.DataFrame(scores), pd.DataFrame(calibration), pd.DataFrame(contrasts)


def fit_and_compare(d, frozen, out, bootstrap=BOOTSTRAP_DRAWS):
    """Select only penalties in training folds; fit the designated acoustic architecture."""
    if not isinstance(bootstrap, (int, np.integer)) or bootstrap < 1:
        raise ValueError("Positive integer comparison bootstrap count required.")
    data = d.reset_index(drop=True)
    natural = data.CallType.ne("control")
    if (len(data) != 278 or data.expID.nunique() != 139 or data.csv_line.nunique() != len(data)
            or data.pair_track.nunique() != 28 or data.pair_track.isna().any()
            or not data.groupby("expID").CallType.agg(lambda s: len(s) == 2 and s.eq("control").sum() == 1).all()
            or not data.a_flag.eq(data.ApproachYesNo.eq(1)).all()
            or not data.v_any.eq(data.VocalNcalls.gt(0)).all()
            or int(data.a_flag.sum()) != 23 or int(data.v_any.sum()) != 85
            or int(data.loc[natural, "a_flag"].sum()) != 23
            or not data.state_main.eq(4*data.h + 2*data.v_any + data.a_flag).all()):
        raise ValueError("Input disagrees with the verified 139-pair and 23/85 event definitions.")

    output = Path(out)
    output.mkdir(parents=True, exist_ok=True)
    predictions, outer_rows, inner_rows, scaling_rows, tuning_rows = [], [], [], [], []
    for validation, group in VALIDATION_GROUPS.items():
        for outer_fold, (train, test) in enumerate(folds(data, group, n=5)):
            _check_split(data, train, test, group)
            train_data, test_data = data.iloc[train].reset_index(drop=True), data.iloc[test]
            split_list = list(folds(train_data, group, n=3))
            outer_rows.extend(dict(validation=validation, fold=outer_fold, csv_line=row.csv_line,
                                   expID=row.expID, pair_track=row.pair_track)
                              for row in test_data.itertuples())
            for inner_fold, (inner_train, inner_test) in enumerate(split_list):
                _check_split(train_data, inner_train, inner_test, group)
                if set(train_data.iloc[inner_test].csv_line) & set(test_data.csv_line):
                    raise ValueError("Inner tuning encountered an outer held-out playback.")
                inner_rows.extend(dict(validation=validation, outer_fold=outer_fold,
                                       inner_fold=inner_fold, csv_line=row.csv_line)
                                  for row in train_data.iloc[inner_test].itertuples())
            for method in METHODS:
                lam = _tune(train_data, frozen, method, split_list, validation, outer_fold,
                            scaling_rows, tuning_rows)
                model = AcousticJoint(method, lam, frozen).fit(train_data)
                scaling_rows.append(_record_scale(model, validation, outer_fold, -1))
                pred = add_probs(test_data[KEYS], model.predict(test_data))
                pred.insert(0, "validation", validation)
                pred.insert(1, "model", method)
                pred.insert(2, "fold", outer_fold)
                pred.insert(3, "state", test_data.state_main)
                pred.insert(4, "lambda_value", lam)
                predictions.append(pred)

    oof = pd.concat(predictions, ignore_index=True)
    if (oof.duplicated(["validation", "model", "csv_line"]).any()
            or len(oof) != len(data) * len(VALIDATION_GROUPS) * len(METHODS)):
        raise ValueError("Incomplete or repeated outer predictions.")
    final_splits = list(folds(data, "expID", n=5))
    for inner_fold, (train, test) in enumerate(final_splits):
        _check_split(data, train, test, "expID")
        inner_rows.extend(dict(validation="full_training", outer_fold=-1, inner_fold=inner_fold,
                               csv_line=row.csv_line) for row in data.iloc[test].itertuples())
    lam = _tune(data, frozen, SELECTED, final_splits, "full_training", -1,
                scaling_rows, tuning_rows)
    selected = AcousticJoint(SELECTED, lam, frozen).fit(data)
    scaling_rows.append(_record_scale(selected, "full_training", -1, -1))
    scores, calibration, comparisons = _comparison_tables(oof, bootstrap)
    tables = {
        "joint_oof": oof, "scores": scores, "calibration": calibration,
        "comparisons": comparisons, "tuning": pd.DataFrame(tuning_rows),
        "folds": pd.DataFrame(outer_rows), "inner_folds": pd.DataFrame(inner_rows),
        "scalers": pd.DataFrame(scaling_rows),
    }
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False, float_format="%.16g", lineterminator="\n")
    return selected
