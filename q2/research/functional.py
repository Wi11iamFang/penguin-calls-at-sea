"""Nested grouped test of Q2 cue integration on net vocal response.

The frozen M7 curves come from a separate propagation experiment. This tests
conditional functional prediction, not calibrated auditory recognition or
causality. No Q1 or uncommitted Q3 implementation is required.
"""
import argparse
import hashlib
import json
import platform
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.special import logsumexp
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from ..fusion_models import restore, predict_supported

CALLS = ("flat", "mod", "tv")
CONTEXTS = ("commuting", "searching", "after")
METRICS = ("spectrogram", "amplitude_spectrum", "envelope")
CURVE_CALL = {"flat": "flat", "mod": "modulated", "tv": "twovoice"}
CS = (.1, 1., 10.)
SEED = 2026112708
WEIGHTS = {
    "equal": (1 / 3, 1 / 3, 1 / 3),
    "spectral": (.4, .4, .2),
    "temporal": (.25, .25, .5),
}
RHOS = {"mean": 1., "geometric": 0., "softmin": -2.}
# Tie order is frozen before inspecting this run's outcomes.
CANDIDATES = (
    "base", "distance_quad",
    "mean_equal", "geometric_equal", "softmin_equal", "hard_min",
    "mean_spectral", "geometric_spectral", "softmin_spectral",
    "mean_temporal", "geometric_temporal", "softmin_temporal",
)
COMPENSATION = ("mean_equal", "geometric_equal", "softmin_equal", "hard_min")
WEIGHTED = CANDIDATES[2:]
METHODS = ("base", "distance_quad", *COMPENSATION,
           "selected_compensation", "selected_weights")
BASE_FEATURES = (
    "flat", "mod", "tv", "searching", "after",
    "natural_searching", "natural_after", "log_distance_50",
    "flat_log_distance", "mod_log_distance", "tv_log_distance",
    "log_group_size_8", "log1p_before_calls",
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cue_score(parts, rho, weights):
    """Generalized mean of positive component fidelities, one row per stimulus.

    Hard minimum is independent of strictly positive weights. No clipping of
    nonpositive observations silently changes the scale of a correlation.
    """
    values = np.asarray(parts, dtype=float)
    w = np.asarray(weights, dtype=float)
    if values.ndim != 2 or values.shape[1] != 3:
        raise ValueError("Expected an n by 3 matrix")
    if not np.isfinite(values).all() or np.any(values <= 0) or np.any(values > 1):
        raise ValueError("Cue integration requires finite values in (0,1]")
    if w.shape != (3,) or not np.isfinite(w).all() or np.any(w <= 0):
        raise ValueError("Expected three finite, strictly positive weights")
    if not np.isclose(w.sum(), 1., atol=1e-12, rtol=0):
        raise ValueError("Weights must sum to one")
    if rho == "min" or rho == -np.inf:
        return values.min(axis=1)
    rho = float(rho)
    if not np.isfinite(rho):
        raise ValueError("Invalid generalized-mean exponent")
    log_values = np.log(values)
    if abs(rho) < 1e-8:
        return np.exp(log_values @ w)
    return np.exp(logsumexp(rho * log_values + np.log(w), axis=1) / rho)


def read_inputs(path, strict=True):
    path = Path(path)
    frame = pd.read_csv(path)
    source_file = path.with_name("source.json")
    if strict:
        if not source_file.is_file():
            raise ValueError("Strict input requires the adjacent source.json")
        provenance = json.loads(source_file.read_text(encoding="utf-8"))
        if provenance.get("derived_file") != path.name or provenance.get("derived_sha256") != sha(path):
            raise ValueError("Derived data does not match its source manifest")
    return validate_inputs(frame, strict=strict)


def validate_inputs(frame, strict=True):
    needed = {
        "source_row_1based", "expID", "Context", "Type", "CallType",
        "PlaybackTrack", "Distance", "Npenguins",
        "VocalNcallsBefore", "VocalNcalls", "VocalYesNo",
    }
    if not needed.issubset(frame):
        raise ValueError(f"Missing columns: {sorted(needed-set(frame))}")
    d = frame.copy().reset_index(drop=True)
    if d[list(needed)].isna().any().any():
        raise ValueError("Required fields must be observed")
    if d.source_row_1based.duplicated().any():
        raise ValueError("Duplicate source row")
    for col in ("source_row_1based", "expID", "Distance", "Npenguins",
                "VocalNcallsBefore", "VocalNcalls", "VocalYesNo"):
        values = pd.to_numeric(d[col], errors="raise").to_numpy(float)
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite {col}")
        if col in ("VocalNcallsBefore", "VocalNcalls"):
            if np.any(values < 0) or not np.all(values == np.floor(values)):
                raise ValueError(f"Invalid count {col}")
        elif col == "VocalYesNo":
            if not np.isin(values, [0, 1]).all():
                raise ValueError("Invalid original event flag")
        elif np.any(values <= 0):
            raise ValueError(f"Nonpositive {col}")
    if not set(d.Type).issubset({"call", "control"}) or not set(d.Context).issubset(CONTEXTS):
        raise ValueError("Unexpected stimulus or context")
    if not set(d.CallType).issubset({"control", *CALLS}):
        raise ValueError("Unexpected call type")
    natural = d.Type.eq("call")
    if not np.array_equal(natural, d.CallType.ne("control")):
        raise ValueError("CallType and Type disagree")
    counts = pd.crosstab(d.expID, d.Type).reindex(columns=["call", "control"], fill_value=0)
    if not np.all(counts.to_numpy() == 1):
        raise ValueError("Each experimental pair must contain one call and one control")
    calls = d[natural].set_index("expID")
    if calls.PlaybackTrack.isna().any():
        raise ValueError("Natural playback track required")
    d["pair_track"] = d.expID.map(calls.PlaybackTrack).astype(str)
    if d[natural].groupby("PlaybackTrack").CallType.nunique().max() != 1:
        raise ValueError("A natural track is associated with multiple call types")
    d["observed"] = (d.VocalNcalls > d.VocalNcallsBefore).astype(int)
    if not np.array_equal(d.observed, d.VocalYesNo.astype(int)):
        raise ValueError("Derived net-vocal event does not match original flag")
    if strict and (len(d), d.expID.nunique(), int(d.observed.sum())) != (278, 139, 81):
        raise ValueError("Expected the fixed 278-row, 139-pair, 81-event dataset")
    if strict and set(d.source_row_1based) != set(range(1, 279)):
        raise ValueError("Source row identity changed")
    return d


class FrozenM7:
    def __init__(self, path):
        self.path = Path(path)
        self.source_hash = sha(path)
        records = json.loads(self.path.read_text(encoding="utf-8"))
        self.curves = {}
        for call in CALLS:
            for metric in METRICS:
                found = [r for r in records if r.get("model_id") == "M7"
                         and r.get("call") == CURVE_CALL[call] and r.get("metric") == metric]
                if len(found) != 1 or found[0].get("implementation") != "M7":
                    raise ValueError(f"Missing or duplicate frozen curve {call}/{metric}")
                curve = restore(found[0])
                if (curve.x[0], curve.x[-1]) != (4., 256.):
                    raise ValueError("Unexpected M7 support")
                self.curves[call, metric] = curve

    def evaluate(self, frame):
        result = np.zeros((len(frame), 3))
        types = frame.CallType.to_numpy()
        if not set(types).issubset({"control", *CALLS}):
            raise ValueError("Unknown call type")
        for call in CALLS:
            take = types == call
            if not take.any():
                continue
            distances = frame.Distance.to_numpy(float)[take]
            for j, metric in enumerate(METRICS):
                result[take, j] = predict_supported(self.curves[call, metric], distances)
        if not np.isfinite(result).all() or np.any(result[types != "control"] <= 0):
            raise ValueError("Invalid frozen component values")
        return result


def make_splits(frame, group="expID", n_splits=5):
    group = {"pair": "expID", "track": "pair_track"}.get(group, group)
    if group not in ("expID", "pair_track") or group not in frame:
        raise ValueError("Use expID or pair_track")
    if frame[group].nunique() < n_splits:
        raise ValueError("Insufficient independent groups")
    result = []
    groups = frame[group].to_numpy()
    for train, test in GroupKFold(n_splits=n_splits).split(np.arange(len(frame)), groups=groups):
        if set(frame.iloc[train].expID) & set(frame.iloc[test].expID):
            raise ValueError("An experimental pair was split")
        if set(groups[train]) & set(groups[test]):
            raise ValueError("Validation group leakage")
        if not set(CALLS).issubset(set(frame.iloc[train].CallType)):
            raise ValueError("A training fold lacks a natural call type")
        result.append((train, test))
    return result


def base_design(frame):
    types = frame.CallType.to_numpy()
    context = frame.Context.to_numpy()
    logd = np.log(frame.Distance.to_numpy(float) / 50.)
    natural = types != "control"
    return np.column_stack([
        *[(types == call).astype(float) for call in CALLS],
        *[(context == c).astype(float) for c in CONTEXTS[1:]],
        *[(natural & (context == c)).astype(float) for c in CONTEXTS[1:]],
        logd, *[(types == call) * logd for call in CALLS],
        np.log(frame.Npenguins.to_numpy(float) / 8.),
        np.log1p(frame.VocalNcallsBefore.to_numpy(float)),
    ])


class Residualizer:
    """Per-natural-call OLS fitted only on the provided training observations."""
    def fit(self, frame, raw_feature):
        z = np.asarray(raw_feature, float)
        if z.shape != (len(frame),) or not np.isfinite(z).all():
            raise ValueError("Invalid raw feature")
        self.coefficients = {}
        for call in CALLS:
            take = frame.CallType.to_numpy() == call
            if take.sum() < 2:
                raise ValueError(f"Insufficient training values for {call}")
            logd = np.log(frame.Distance.to_numpy(float)[take] / 50.)
            if np.ptp(logd) < 1e-12:
                raise ValueError(f"No training distance variation for {call}")
            matrix = np.column_stack([np.ones(take.sum()), logd])
            self.coefficients[call] = np.linalg.lstsq(matrix, z[take], rcond=None)[0]
        return self

    def transform(self, frame, raw_feature):
        z = np.asarray(raw_feature, float)
        if z.shape != (len(frame),) or not np.isfinite(z).all():
            raise ValueError("Invalid raw feature")
        out = np.zeros(len(frame))
        for call in CALLS:
            take = frame.CallType.to_numpy() == call
            logd = np.log(frame.Distance.to_numpy(float)[take] / 50.)
            b0, b1 = self.coefficients[call]
            out[take] = z[take] - b0 - b1 * logd
        # Remove numerical projection residue before StandardScaler can amplify it.
        out[np.abs(out) < 1e-12] = 0.
        return out


def raw_features(frame, parts):
    parts = np.asarray(parts, float)
    if parts.shape != (len(frame), 3):
        raise ValueError("Component matrix not aligned with input rows")
    natural = frame.CallType.ne("control").to_numpy()
    if not np.all(parts[~natural] == 0):
        raise ValueError("Control must not have penguin cue values")
    values = {"base": None, "distance_quad": np.where(
        natural, np.log(frame.Distance.to_numpy(float) / 50.) ** 2, 0.)}
    for name in WEIGHTED:
        out = np.zeros(len(frame))
        if name == "hard_min":
            out[natural] = cue_score(parts[natural], "min", WEIGHTS["equal"])
        else:
            rule, weight = name.split("_")
            out[natural] = cue_score(parts[natural], RHOS[rule], WEIGHTS[weight])
        values[name] = out
    return values


def fit_predict(train, test, y_train, raw_train, raw_test, C):
    y = np.asarray(y_train, int)
    if y.shape != (len(train),) or set(y) != {0, 1}:
        raise ValueError("Training labels must contain both binary outcomes")
    a, b = base_design(train), base_design(test)
    details = {"extra_coefficient_standardized": None,
               "extra_coefficient_unscaled": None, "residualizer": None}
    if raw_train is not None:
        projector = Residualizer().fit(train, raw_train)
        ar = projector.transform(train, raw_train)
        br = projector.transform(test, raw_test)
        a, b = np.column_stack([a, ar]), np.column_stack([b, br])
        details["residualizer"] = {k: v.tolist() for k, v in projector.coefficients.items()}
    elif raw_test is not None:
        raise ValueError("Mismatched extra-feature configuration")
    scaler = StandardScaler().fit(a)
    model = LogisticRegression(C=float(C), solver="lbfgs", max_iter=3000,
                               tol=1e-9, random_state=SEED)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(scaler.transform(a), y)
    prediction = model.predict_proba(scaler.transform(b))[:, 1]
    if not np.isfinite(prediction).all():
        raise RuntimeError("Nonfinite fitted probability")
    details.update(scaler_mean=scaler.mean_.tolist(), scaler_scale=scaler.scale_.tolist(),
                   model_coefficients=model.coef_[0].tolist(),
                   intercept=float(model.intercept_[0]), iterations=int(model.n_iter_[0]))
    if raw_train is not None:
        details["extra_coefficient_standardized"] = float(model.coef_[0, -1])
        details["extra_coefficient_unscaled"] = float(model.coef_[0, -1] / scaler.scale_[-1])
    return prediction, details


def select_inner(frame, parts, group="expID"):
    """Evaluate candidates using only the given outer-training frame."""
    group = {"pair": "expID", "track": "pair_track"}.get(group, group)
    raw = raw_features(frame, parts)
    y = frame.observed.to_numpy(int)
    fold_membership = []
    splits = make_splits(frame, group, n_splits=4)
    for inner, (train, test) in enumerate(splits, 1):
        for i in test:
            row = frame.iloc[i]
            fold_membership.append(dict(inner_fold=inner,
                source_row_1based=int(row.source_row_1based), expID=int(row.expID),
                pair_track=row.pair_track, role="inner_validation"))
    scores = []
    for order, candidate in enumerate(CANDIDATES):
        for C in CS:
            oof = np.full(len(frame), np.nan)
            for train, test in splits:
                feature = raw[candidate]
                prediction, _ = fit_predict(frame.iloc[train], frame.iloc[test], y[train],
                    None if feature is None else feature[train],
                    None if feature is None else feature[test], C)
                oof[test] = prediction
            if not np.isfinite(oof).all():
                raise RuntimeError("Incomplete inner predictions")
            scores.append(dict(candidate=candidate, candidate_order=order, C=C,
                inner_brier=float(np.mean((oof-y)**2)),
                inner_log_loss=binary_log_loss(y, oof), n_inner_scored=len(y),
                n_inner_groups=int(frame[group].nunique())))
    return pd.DataFrame(scores), pd.DataFrame(fold_membership)


def choose(table, allowed):
    permitted = table[table.candidate.isin(allowed)].copy()
    if permitted.empty:
        raise ValueError("No eligible candidate")
    permitted["tie_brier"] = permitted.inner_brier.round(12)
    return permitted.sort_values(["tie_brier", "candidate_order", "C"]).iloc[0]


def binary_log_loss(y, p):
    p = np.clip(np.asarray(p, float), 1e-15, 1-1e-15)
    y = np.asarray(y, float)
    return float(-np.mean(y*np.log(p)+(1-y)*np.log1p(-p)))


def summarize(oof):
    scores, calibration = [], []
    subsets = {"all": np.ones(len(oof), bool),
               "natural": oof.Type.eq("call").to_numpy(),
               "control": oof.Type.eq("control").to_numpy()}
    for subset, take in subsets.items():
        block = oof[take]
        y = block.observed.to_numpy()
        for method in METHODS:
            p = block["p_"+method].to_numpy()
            scores.append(dict(method=method, subset=subset, n=len(y),
                pairs=int(block.expID.nunique()), tracks=int(block.pair_track.nunique()),
                events=int(y.sum()), brier=float(np.mean((p-y)**2)),
                log_loss=binary_log_loss(y,p), mean_prediction=float(p.mean()),
                observed_rate=float(y.mean()), calibration_bias=float(p.mean()-y.mean())))
            bins = np.minimum((p*5).astype(int), 4)
            for bucket in range(5):
                chosen = bins == bucket
                calibration.append(dict(method=method, subset=subset, bin=bucket,
                    lower=bucket/5, upper=(bucket+1)/5, n=int(chosen.sum()),
                    observed_rate=float(y[chosen].mean()) if chosen.any() else np.nan,
                    mean_prediction=float(p[chosen].mean()) if chosen.any() else np.nan))
    return pd.DataFrame(scores), pd.DataFrame(calibration)


def bootstrap_comparisons(oof, group, draws=5000, seed=SEED):
    """Paired fixed-OOF cluster bootstrap; no model refitting in resamples."""
    if draws < 1:
        raise ValueError("Bootstrap draws must be positive")
    group = {"pair": "expID", "track": "pair_track"}.get(group, group)
    rows = []
    generator = np.random.default_rng(seed)
    for subset in ("all", "natural", "control"):
        block = oof if subset == "all" else oof[oof.Type.eq("call" if subset == "natural" else "control")]
        groups, codes = np.unique(block[group].astype(str), return_inverse=True)
        count = np.bincount(codes)
        weights = generator.multinomial(len(groups), np.full(len(groups), 1/len(groups)), size=draws)
        denominator = weights @ count
        y = block.observed.to_numpy(float)
        losses = {}
        for method in METHODS:
            p = block["p_"+method].to_numpy(float)
            pp = np.clip(p,1e-15,1-1e-15)
            losses[method] = {"brier": (p-y)**2,
                "log_loss": -y*np.log(pp)-(1-y)*np.log1p(-pp)}
        for method in ("selected_compensation", "selected_weights"):
            for reference in ("base", "distance_quad", "mean_equal"):
                for metric in ("brier", "log_loss"):
                    differences = losses[method][metric]-losses[reference][metric]
                    totals = np.bincount(codes, weights=differences, minlength=len(groups))
                    resampled = (weights @ totals)/denominator
                    lower, upper = np.quantile(resampled,[.025,.975])
                    rows.append(dict(method=method, reference=reference, subset=subset,
                        metric=metric, difference=float(differences.mean()),
                        lower=float(lower), upper=float(upper), n=len(block),
                        groups=len(groups), group=group, draws=draws, seed=seed,
                        interval_scope="paired_fixed_oof_cluster_composition_not_retrained_selection"))
    return pd.DataFrame(rows)


def validate(frame, cues, out, group="expID", bootstrap=5000):
    group = {"pair": "expID", "track": "pair_track"}.get(group, group)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    validation = "pair" if group == "expID" else "track"
    raw = raw_features(frame,cues)
    y = frame.observed.to_numpy(int)
    probabilities = {name: np.full(len(frame),np.nan) for name in METHODS}
    assignments, tuning, membership, selections, coefficients = [], [], [], [], []
    preprocess = []
    for outer, (train,test) in enumerate(make_splits(frame,group,n_splits=5),1):
        a = frame.iloc[train].reset_index(drop=True)
        b = frame.iloc[test].reset_index(drop=True)
        inner, inner_members = select_inner(a,cues[train],group)
        inner["outer_fold"] = outer
        inner_members["outer_fold"] = outer
        tuning.append(inner)
        membership.append(inner_members)
        cache = {}
        for method in METHODS:
            allowed = COMPENSATION if method == "selected_compensation" else (
                WEIGHTED if method == "selected_weights" else (method,))
            best = choose(inner,allowed)
            key = (best.candidate,float(best.C))
            if key not in cache:
                feature = raw[best.candidate]
                cache[key] = fit_predict(a,b,y[train],
                    None if feature is None else feature[train],
                    None if feature is None else feature[test],best.C)
            prediction, details = cache[key]
            probabilities[method][test] = prediction
            selections.append(dict(method=method, outer_fold=outer,
                candidate=best.candidate,C=float(best.C),
                inner_brier=float(best.inner_brier), inner_log_loss=float(best.inner_log_loss),
                n_train=len(train), n_test=len(test),
                train_groups=int(a[group].nunique()),test_groups=int(b[group].nunique())))
            coefficients.append(dict(method=method, outer_fold=outer,candidate=best.candidate,
                C=float(best.C),extra_coefficient_standardized=details["extra_coefficient_standardized"],
                extra_coefficient_unscaled=details["extra_coefficient_unscaled"]))
            preprocess.append(dict(method=method,outer_fold=outer,candidate=best.candidate,
                                   C=float(best.C),**details))
        for i in test:
            row = frame.iloc[i]
            assignments.append(dict(source_row_1based=int(row.source_row_1based),
                expID=int(row.expID),pair_track=row.pair_track,outer_fold=outer))
        print(f"{validation} outer fold {outer}/5 completed",flush=True)
    if any(not np.isfinite(p).all() for p in probabilities.values()):
        raise RuntimeError("Incomplete outer predictions")
    oof = frame[["source_row_1based","expID","pair_track","Type","CallType","Context",
                 "Distance","Npenguins","VocalNcallsBefore","observed"]].copy()
    assignment = pd.DataFrame(assignments)
    oof["outer_fold"] = oof.source_row_1based.map(assignment.set_index("source_row_1based").outer_fold)
    for method,p in probabilities.items():
        oof["p_"+method] = p
    scores,calibration = summarize(oof)
    comparisons = bootstrap_comparisons(oof,group,bootstrap,SEED+(group=="pair_track"))
    tables = {"oof":oof,"outer_folds":assignment,"inner_folds":pd.concat(membership,ignore_index=True),
              "inner_scores":pd.concat(tuning,ignore_index=True),
              "selections":pd.DataFrame(selections),"coefficients":pd.DataFrame(coefficients),
              "scores":scores,"calibration":calibration,"paired_differences":comparisons}
    for name,table in tables.items():
        table.to_csv(out/(name+".csv"),index=False,float_format="%.12g",lineterminator="\n")
    (out/"outer_preprocessing.json").write_text(json.dumps(preprocess,indent=2),encoding="utf-8",newline="\n")
    return tables


def run(data, curves, out, bootstrap=5000, validation="both"):
    data,curves,out = Path(data),Path(curves),Path(out)
    frame = read_inputs(data)
    frozen = FrozenM7(curves)
    cues = frozen.evaluate(frame)
    root = Path(__file__).resolve().parents[2]
    protocol = Path(__file__).with_name("FUNCTIONAL_PROTOCOL.md")
    source = data.with_name("source.json")
    before = {"behavior_inputs":sha(data),"source_manifest":sha(source),
              "frozen_curve_parameters":sha(curves),"protocol":sha(protocol)}
    out.mkdir(parents=True,exist_ok=True)
    audit = dict(rows=len(frame),pairs=int(frame.expID.nunique()),
        natural_tracks=int(frame.pair_track.nunique()),events=int(frame.observed.sum()),
        natural_events=int(frame.loc[frame.Type.eq("call"),"observed"].sum()),
        control_events=int(frame.loc[frame.Type.eq("control"),"observed"].sum()),
        distance_min=float(frame.Distance.min()),distance_max=float(frame.Distance.max()),
        propagation_support=[4,256],excluded_pairs=0,
        pair_distance_disagreements=int((frame.groupby("expID").Distance.nunique()>1).sum()),
        target="VocalNcalls > VocalNcallsBefore, matching VocalYesNo",
        q1_predictions_used=False,control_cues_zero=bool((cues[frame.Type.eq("control")]==0).all()))
    (out/"data_audit.json").write_text(json.dumps(audit,indent=2),encoding="utf-8",newline="\n")
    feature_table = frame[["source_row_1based","expID","Type","CallType","Distance"]].copy()
    for j,metric in enumerate(METRICS):feature_table["M7_"+metric]=cues[:,j]
    for name,values in raw_features(frame,cues).items():
        if values is not None:feature_table[name]=values
    feature_table.to_csv(out/"frozen_cue_values.csv",index=False,float_format="%.12g",lineterminator="\n")
    summaries=[]
    written = [out/"data_audit.json", out/"frozen_cue_values.csv", out/"scores.csv"]
    for label,group in (("pair","expID"),("track","pair_track")):
        if validation not in ("both",label):continue
        tables=validate(frame,cues,out/label,group,bootstrap)
        table=tables["scores"].copy();table["validation"]=label;summaries.append(table)
        written.extend(out/label/(name+".csv") for name in tables)
        written.append(out/label/"outer_preprocessing.json")
    pd.concat(summaries,ignore_index=True).to_csv(out/"scores.csv",index=False,float_format="%.12g",lineterminator="\n")
    after={"behavior_inputs":sha(data),"source_manifest":sha(source),
           "frozen_curve_parameters":sha(curves),"protocol":sha(protocol)}
    if before != after:raise RuntimeError("A frozen input changed during analysis")
    code_paths=[Path(__file__),root/"q2/fusion_models.py",root/"q2/models.py"]
    products={p.relative_to(out).as_posix():sha(p) for p in written}
    manifest=dict(version="q2-functional-v1",input_hashes=before,
        source_data=json.loads(source.read_text(encoding="utf-8")),
        code_hashes={p.relative_to(root).as_posix():sha(p) for p in code_paths},
        python=platform.python_version(),packages={"numpy":np.__version__,"pandas":pd.__version__,
            "scipy":scipy.__version__,"scikit_learn":sklearn.__version__},
        candidate_order=list(CANDIDATES),C_values=list(CS),output_methods=list(METHODS),
        rho_values={**RHOS,"hard_min":"negative_infinity"},
        weights=WEIGHTS,base_features=BASE_FEATURES,outer_folds=5,inner_folds=4,
        bootstrap_draws=bootstrap,bootstrap_seed_pair=SEED,bootstrap_seed_track=SEED+1,
        validation=validation,output_sha256=products,
        input_unchanged=True,changed_production_model=False,
        scope="exploratory cross-dataset functional prediction; not new-sample or auditory calibration",
        residualization="per natural call type train-only OLS on intercept and log distance",
        control_extra_feature="zero before and after residualization",
        model_selection="all candidate and C choices inside each outer training set",
        uncertainty="paired cluster bootstrap of fixed nested OOF; no model refitting in resamples")
    (out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8",newline="\n")
    return manifest


def main():
    root=Path(__file__).resolve().parents[2]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=Path(__file__).parent/"data/behavior_inputs.csv")
    parser.add_argument("--curves",type=Path,default=root/"results/q2/fusion/fitted_parameters.json")
    parser.add_argument("--out",type=Path,default=root/"results/q2/functional")
    parser.add_argument("--bootstrap",type=int,default=5000)
    parser.add_argument("--validation",choices=["pair","track","both"],default="both")
    args=parser.parse_args()
    manifest=run(args.data,args.curves,args.out,args.bootstrap,args.validation)
    print(json.dumps({"output":str(args.out),"validation":manifest["validation"],
                      "input_unchanged":manifest["input_unchanged"]},ensure_ascii=False))


if __name__=="__main__":
    main()
