"""Independent checks of structure replacement and fixed-model decision artifacts.

Does not import either implementation under test. It reconstructs designs,
frozen curves and Q3 probabilities directly, checks train-only preprocessing,
replays nested C scores, and re-evaluates decision boundaries numerically.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
CALLS = ("flat", "mod", "tv")
METRICS = ("spectrogram", "amplitude_spectrum", "envelope")
METHODS = ("compact", "free", "acoustic", "quadratic")
FREE_NAMES = ("flat","mod","tv","searching","after","natural_searching","natural_after",
              "log_distance_50","flat_log_distance","mod_log_distance","tv_log_distance",
              "log_group_size_8","log1p_before_calls")
COMPACT_NAMES = FREE_NAMES[:8]+FREE_NAMES[11:]
FEATURE_NAMES = {"compact":COMPACT_NAMES,"free":FREE_NAMES,
                 "acoustic":COMPACT_NAMES+("frozen_M7_equal_mean",),
                 "quadratic":COMPACT_NAMES+("natural_log_distance_squared",)}
WEIGHTS = {"equal": np.ones(3)/3, "spectral": np.array([.4,.4,.2]),
           "temporal": np.array([.25,.25,.5])}
SEED = 2026112708


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def close(a, b, tol=2e-10):
    np.testing.assert_allclose(a, b, rtol=0, atol=tol, equal_nan=True)


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_table(path):
    return pd.read_csv(path)


def check_manifest(folder):
    manifest = load_json(folder/"manifest.json")
    for name, expected in manifest.get("input_hashes", {}).items():
        path = Path(manifest["input_paths"][name])
        assert digest(path) == expected, ("input hash", name)
    for name, expected in manifest.get("code_hashes", {}).items():
        assert digest(ROOT/name) == expected, ("code hash", name)
    for name, expected in manifest.get("output_sha256", {}).items():
        assert digest(folder/name) == expected, ("output hash", name)
    return manifest


def source_frame():
    frame = read_table(ROOT/"q2/research/data/behavior_inputs.csv")
    frame = frame.sort_values("source_row_1based").reset_index(drop=True)
    frame["observed"] = (frame.VocalNcalls > frame.VocalNcallsBefore).astype(int)
    tracks = frame[frame.Type.eq("call")].set_index("expID").PlaybackTrack
    frame["pair_track"] = frame.expID.map(tracks).astype(str)
    assert (len(frame), frame.expID.nunique(), frame.pair_track.nunique(), frame.observed.sum()) == (278,139,28,81)
    assert frame.source_row_1based.tolist() == list(range(1,279))
    np.testing.assert_array_equal(frame.observed, frame.VocalYesNo)
    return frame


def parameters():
    rows = load_json(ROOT/"results/q2/fusion/fitted_parameters.json")
    return {(r["call"],r["metric"]):r["params"] for r in rows if r["model_id"] == "M7"}


def parts_at(call, distance, frozen):
    alias = {"flat":"flat", "mod":"modulated", "tv":"twovoice"}[call]
    distances = np.asarray(distance, float)
    assert np.all((distances >= 4) & (distances <= 256))
    return np.stack([frozen[alias, metric]["a"] / (1 + np.exp(
        frozen[alias, metric]["power"] * (np.log(distances)-frozen[alias, metric]["log_midpoint"])))
        for metric in METRICS], axis=-1)


def frozen_cues(frame, frozen):
    values = np.zeros((len(frame),3))
    for call in CALLS:
        selected = frame.CallType.eq(call).to_numpy()
        values[selected] = parts_at(call, frame.loc[selected,"Distance"].to_numpy(), frozen)
    return values


def designs(frame, cues):
    natural = frame.Type.eq("call").to_numpy()
    logd = np.log(frame.Distance.to_numpy()/50.)
    full = np.column_stack([
        *[frame.CallType.eq(call).to_numpy(float) for call in CALLS],
        *[frame.Context.eq(c).to_numpy(float) for c in ("searching","after")],
        *[(natural & frame.Context.eq(c).to_numpy()).astype(float) for c in ("searching","after")],
        logd, *[frame.CallType.eq(call).to_numpy()*logd for call in CALLS],
        np.log(frame.Npenguins.to_numpy()/8.), np.log1p(frame.VocalNcallsBefore.to_numpy())])
    compact = np.concatenate((full[:,:8],full[:,11:]),axis=1)
    return {"compact": compact, "free": full,
            "acoustic": np.column_stack((compact,cues.mean(axis=1))),
            "quadratic": np.column_stack((compact,natural*logd**2))}


def row_loss(y, probability, metric):
    if metric == "brier":
        return (probability-y)**2
    p = np.clip(probability,1e-15,1-1e-15)
    return -y*np.log(p)-(1-y)*np.log1p(-p)


def groups_check(frame, assignments, group, folds):
    assert len(assignments) == len(frame)
    assert not assignments.source_row_1based.duplicated().any()
    aligned = assignments.set_index("source_row_1based").loc[frame.source_row_1based]
    assert aligned.outer_fold.nunique() == folds
    assert pd.DataFrame({"group":frame[group].to_numpy(),"fold":aligned.outer_fold.to_numpy()}).groupby("group").fold.nunique().max() == 1
    assert pd.DataFrame({"pair":frame.expID.to_numpy(),"fold":aligned.outer_fold.to_numpy()}).groupby("pair").fold.nunique().max() == 1
    expected = np.zeros(len(frame),int)
    for fold,(_,test) in enumerate(GroupKFold(folds).split(frame,groups=frame[group]),1):
        expected[test] = fold
    np.testing.assert_array_equal(aligned.outer_fold,expected)
    return aligned.outer_fold.to_numpy()


def q3_probabilities(table, model):
    states = np.array([[int(bit) for bit in format(i,"03b")] for i in range(8)])
    pair_states = np.column_stack((states[:,0]*states[:,1],states[:,0]*states[:,2],states[:,1]*states[:,2]))
    x = np.column_stack([np.ones(len(table)),
        table.Context.eq("searching"),table.Context.eq("after"),
        *[table.CallType.eq(call) for call in CALLS],np.log(table.Distance.to_numpy()/50.),
        np.log(table.Npenguins.to_numpy()/8.),np.log1p(table.VocalNcallsBefore.to_numpy())])
    assert model["family"] == "bernoulli"
    theta = np.asarray(model["theta"])
    logits = x @ theta[:-3].reshape(9,3) @ states.T + pair_states @ theta[-3:]
    return softmax(logits,axis=1), states


def integrated(parts, candidate):
    parts = np.asarray(parts,float)
    if candidate == "hard_min":
        return parts.min(axis=-1)
    rule, weight = candidate.split("_")
    w = WEIGHTS[weight]
    if rule == "mean":
        return parts @ w
    positive = np.all(parts > 0,axis=-1)
    answer = np.zeros(parts.shape[:-1],float)
    if rule == "geometric":
        answer[positive] = np.prod(parts[positive]**w,axis=-1)
    elif rule == "softmin":
        answer[positive] = 1/np.sqrt((parts[positive]**-2)@w)
    else:
        raise AssertionError(candidate)
    return answer


def first_range(function, threshold, lo, hi):
    """Independent dense log-grid cross-check for the current frozen functions."""
    x = np.geomspace(lo,hi,12001)
    values = np.asarray(function(x),float)-threshold
    if values[0] < -1e-11:
        return "below_near", np.nan
    failures = np.flatnonzero(values < -1e-11)
    if not len(failures):
        return "right_censored", hi
    k = failures[0]
    root = brentq(lambda d:float(function(np.array([d]))[0])-threshold,x[k-1],x[k],xtol=1e-10)
    return "crossing", root


def check_protected(path):
    if path is None:
        return None
    record = load_json(path)
    for filename, expected in record["files"].items():
        assert digest(ROOT/filename) == expected, ("protected production file",filename)
    return len(record["files"])


def check_structure(folder, frame, cues, replay_inner=True):
    manifest = check_manifest(folder)
    matrices = designs(frame,cues)
    y = frame.observed.to_numpy(int)
    all_comparisons = []
    validations = []
    for label, group in (("pair","expID"),("track","pair_track")):
        if manifest["validation"] not in ("both",label):
            continue
        base = folder/label
        oof = read_table(base/"oof.csv").sort_values("source_row_1based").reset_index(drop=True)
        assert len(oof) == 278
        for column in ("source_row_1based","expID","Type","CallType","Context","Distance","Npenguins","VocalNcallsBefore","observed"):
            np.testing.assert_array_equal(oof[column],frame[column])
        fold_id = groups_check(frame,read_table(base/"outer_folds.csv"),group,5)
        np.testing.assert_array_equal(oof.outer_fold,fold_id)
        selections = read_table(base/"selections.csv")
        tuning = read_table(base/"inner_scores.csv")
        membership = read_table(base/"inner_folds.csv")
        records = load_json(base/"outer_preprocessing.json")
        coefficient_table = read_table(base/"coefficients.csv")
        assert len(records) == len(selections) == 20
        assert len(tuning) == 60
        assert not selections.duplicated(["method","outer_fold"]).any()
        assert not tuning.duplicated(["candidate","C","outer_fold"]).any()
        for outer in range(1,6):
            train = np.flatnonzero(fold_id != outer)
            test = np.flatnonzero(fold_id == outer)
            block = frame.iloc[train].reset_index(drop=True)
            inside = membership[membership.outer_fold.eq(outer)]
            assert set(inside.source_row_1based) == set(block.source_row_1based)
            assert not inside.source_row_1based.duplicated().any()
            inner_id = inside.set_index("source_row_1based").loc[block.source_row_1based].inner_fold.to_numpy()
            splits = list(GroupKFold(4).split(block,groups=block[group]))
            for inner, (a,b) in enumerate(splits,1):
                assert set(block.iloc[b].source_row_1based) == set(inside.loc[inside.inner_fold.eq(inner),"source_row_1based"])
                assert not set(block.iloc[a].expID) & set(block.iloc[b].expID)
            for method in METHODS:
                table = tuning[tuning.outer_fold.eq(outer) & tuning.candidate.eq(method)].copy()
                assert set(table.C) == {.1,1.,10.}
                if replay_inner:
                    for row in table.itertuples(index=False):
                        predicted = np.zeros(len(train))
                        for a,b in splits:
                            scaler = StandardScaler().fit(matrices[method][train[a]])
                            model = LogisticRegression(C=float(row.C),solver="lbfgs",max_iter=3000,
                                                       tol=1e-9,random_state=SEED)
                            model.fit(scaler.transform(matrices[method][train[a]]),y[train[a]])
                            predicted[b] = model.predict_proba(scaler.transform(matrices[method][train[b]]))[:,1]
                        # Independently assembled arrays may have a different
                        # memory order; floating-point accumulation can move
                        # the L-BFGS stopping iteration without changing the
                        # statistical design or train-only transformations.
                        close(row.inner_brier,np.mean(row_loss(y[train],predicted,"brier")),1e-8)
                        close(row.inner_log_loss,np.mean(row_loss(y[train],predicted,"log_loss")),1e-8)
                table["rounded"] = table.inner_brier.round(12)
                best = table.sort_values(["rounded","C"]).iloc[0]
                selected = selections[selections.outer_fold.eq(outer) & selections.method.eq(method)]
                assert len(selected) == 1
                selected = selected.iloc[0]
                assert selected.C == best.C
                close([selected.inner_brier,selected.inner_log_loss],[best.inner_brier,best.inner_log_loss])
                x = matrices[method]
                record = next(r for r in records if r["method"] == method and r["outer_fold"] == outer)
                assert record["residualization"] == "none"
                assert record["feature_count"] == x.shape[1]
                assert tuple(record["feature_names"]) == FEATURE_NAMES[method]
                assert record["behavior_coefficient_count_including_intercept"] == x.shape[1]+1
                scaler = StandardScaler().fit(x[train])
                close(scaler.mean_,record["scaler_mean"])
                close(scaler.scale_,record["scaler_scale"])
                coefficient = np.asarray(record["model_coefficients"])
                saved_coefficients = coefficient_table[coefficient_table.method.eq(method) & coefficient_table.outer_fold.eq(outer)].set_index("feature")
                assert set(saved_coefficients.index) == {"intercept",*FEATURE_NAMES[method]}
                close(saved_coefficients.loc["intercept","standardized"],record["intercept"])
                close(saved_coefficients.loc["intercept","unscaled"],record["intercept"]-coefficient@(scaler.mean_/scaler.scale_))
                close(saved_coefficients.loc[list(FEATURE_NAMES[method]),"standardized"],coefficient)
                close(saved_coefficients.loc[list(FEATURE_NAMES[method]),"unscaled"],coefficient/scaler.scale_)
                predicted = expit(scaler.transform(x[test]) @ np.asarray(record["model_coefficients"])+record["intercept"])
                close(predicted,oof.loc[test,"p_"+method])
        old = read_table(ROOT/f"results/q2/functional/{label}/oof.csv").sort_values("source_row_1based")
        np.testing.assert_array_equal(oof.p_free,old.p_base)
        old_selection = read_table(ROOT/f"results/q2/functional/{label}/selections.csv")
        np.testing.assert_array_equal(selections[selections.method.eq("free")].sort_values("outer_fold").C,
                                     old_selection[old_selection.method.eq("base")].sort_values("outer_fold").C)
        score_table = read_table(base/"scores.csv")
        calibration = read_table(base/"calibration.csv")
        intervals = read_table(base/"paired_differences.csv")
        generator = np.random.default_rng(SEED + (label == "track"))
        for subset in ("all","natural","control"):
            mask = np.ones(len(frame),bool) if subset == "all" else frame.Type.eq("call" if subset == "natural" else "control").to_numpy()
            selected_y = y[mask]
            for method in METHODS:
                p = oof.loc[mask,"p_"+method].to_numpy(float)
                row = score_table[score_table.method.eq(method) & score_table.subset.eq(subset)]
                assert len(row) == 1
                row = row.iloc[0]
                assert (row.n,row.events) == (mask.sum(),selected_y.sum())
                close([row.brier,row.log_loss,row.mean_prediction,row.observed_rate,row.calibration_bias],
                    [np.mean(row_loss(selected_y,p,"brier")),np.mean(row_loss(selected_y,p,"log_loss")),
                     p.mean(),selected_y.mean(),p.mean()-selected_y.mean()])
                bucket = np.minimum((p*5).astype(int),4)
                for k in range(5):
                    cell = calibration[calibration.method.eq(method) & calibration.subset.eq(subset) & calibration.bin.eq(k)].iloc[0]
                    chosen = bucket == k
                    assert cell.n == chosen.sum()
                    close([cell.observed_rate,cell.mean_prediction],
                        [selected_y[chosen].mean() if chosen.any() else np.nan,p[chosen].mean() if chosen.any() else np.nan])
            groups,codes = np.unique(frame.loc[mask,group].astype(str),return_inverse=True)
            rows = intervals[intervals.subset.eq(subset)]
            assert len(rows) == 12 and rows.draws.nunique() == 1
            draws = int(rows.draws.iloc[0])
            weights = generator.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=draws)
            denominator = weights @ np.bincount(codes)
            for row in rows.itertuples(index=False):
                difference = (row_loss(selected_y,oof.loc[mask,"p_"+row.method].to_numpy(),row.metric)
                    -row_loss(selected_y,oof.loc[mask,"p_"+row.reference].to_numpy(),row.metric))
                sampled = weights @ np.bincount(codes,weights=difference,minlength=len(groups)) / denominator
                close([row.difference,row.lower,row.upper],
                    [difference.mean(),*np.quantile(sampled,[.025,.975])],1e-9)
        intervals["validation"] = label
        all_comparisons.append(intervals)
        validations.append({"validation":label,"oof_rows":len(oof),"free_replay_exact":True,
                            "inner_models_replayed":240 if replay_inner else 0,
                            "inner_score_replay_absolute_tolerance":1e-8,
                            "training_preprocessing_verified":20})
    comparisons = pd.concat(all_comparisons,ignore_index=True)
    decision = load_json(folder/"decision.json")
    primary = comparisons[comparisons.method.eq("acoustic") & comparisons.reference.eq("free") & comparisons.metric.eq("brier") & comparisons.subset.isin(["all","natural"])]
    assert len(primary) == 4
    expected = "not_satisfied" if (primary.difference > .002).any() else (
        "satisfied" if (primary.loc[primary.subset.eq("all"),"upper"] <= .002).all() else "uncertain")
    assert decision["compression_tolerance_status"] == expected
    assert decision["practical_brier_tolerance"] == .002
    assert decision["behavior_coefficients_including_intercept"] == {"compact":11,"free":14,"acoustic":12,"quadratic":12}
    assert not decision["changed_production_model"] and not decision["unconditional_adoption_recommended"]
    frozen = read_table(folder/"frozen_cue_values.csv").sort_values("source_row_1based")
    close(frozen[["M7_"+metric for metric in METRICS]],cues)
    close(frozen.acoustic,cues.mean(axis=1))
    close(frozen.quadratic,matrices["quadratic"][:,-1])
    return {"passed":True,"validations":validations,"tolerance_status":expected}


def check_decision(folder, frame, frozen):
    manifest = check_manifest(folder)
    assert manifest["protocol_sha256"] == digest(ROOT/"q2/research/STRUCTURE_DECISION_PROTOCOL.md")
    model = load_json(ROOT/"results/q3/joint_model.json")
    exported = read_table(ROOT/"results/q3/q4_conditional_probabilities.csv")
    probabilities, states = q3_probabilities(exported,model)
    close(probabilities,exported[[f"p_{i:03b}" for i in range(8)]].to_numpy(float),1e-12)
    for key, column in (("p_heads",0),("p_vocal",1),("p_approach",2)):
        close(exported[key],probabilities @ states[:,column],1e-12)
    close(exported.p_any,1-probabilities[:,0],1e-12)
    supports = read_table(folder/"support.csv")
    assert len(supports) == 9 and not supports.duplicated(["CallType","Context"]).any()
    for row in supports.itertuples(index=False):
        d = frame[frame.CallType.eq(row.CallType) & frame.Context.eq(row.Context)]
        assert row.stratum_n == len(d)
        close([row.observed_distance_min_m,row.observed_distance_max_m,row.group_min,row.group_max],
              [d.Distance.min(),d.Distance.max(),d.Npenguins.min(),d.Npenguins.max()])
        close([row.support_min_m,row.support_max_m],[max(4,d.Distance.min()),min(256,d.Distance.max())])
        assert row.group_supported == (d.Npenguins.min() <= 8 <= d.Npenguins.max())
        assert row.baseline_supported == (d.VocalNcallsBefore.min() <= 0 <= d.VocalNcallsBefore.max())
        assert row.exact_group_baseline_n == ((d.Npenguins == 8) & (d.VocalNcallsBefore == 0)).sum()
        assert not row.joint_covariate_support_guaranteed
    support_lookup = {(r.CallType,r.Context):r for r in supports.itertuples(index=False)}
    requirement = read_table(folder/"envelope_requirements.csv")
    assert len(requirement) == 900
    assert not requirement.duplicated(["CallType","Distance","candidate","tau"]).any()
    assert set(requirement.Distance) == {4.,8.,16.,32.,50.,64.,100.,128.,150.,256.}
    assert set(requirement.tau) == {.5,.6,.7} and set(requirement.CallType) == set(CALLS)
    for row in requirement.itertuples(index=False):
        parts = parts_at(row.CallType,row.Distance,frozen)
        close(parts,[row.spectrogram,row.amplitude_spectrum,row.envelope],1e-11)
        value = float(integrated(parts,row.candidate))
        close(value,row.current_score)
        assert row.current_pass == (value >= row.tau-2e-12)
        at_zero = float(integrated(np.array([*parts[:2],0.]),row.candidate))
        at_one = float(integrated(np.array([*parts[:2],1.]),row.candidate))
        close([row.score_at_zero,row.score_at_one],[at_zero,at_one])
        if row.status == "zero_sufficient":
            assert row.required_envelope == 0 and at_zero >= row.tau-2e-12
        elif row.status == "unreachable":
            assert pd.isna(row.required_envelope) and at_one < row.tau+2e-12
        else:
            assert row.status == "reachable" and 0 < row.required_envelope <= 1
            close(integrated(np.array([*parts[:2],row.required_envelope]),row.candidate),row.tau,1e-10)
            smaller = max(0.,row.required_envelope-1e-6)
            assert integrated(np.array([*parts[:2],smaller]),row.candidate) < row.tau
    ranges = read_table(folder/"decision_ranges.csv")
    assert len(ranges) == 1620
    keys = ["CallType","Context","goal","candidate","tau","q"]
    assert not ranges.duplicated(keys).any()
    assert set(ranges.tau) == {.5,.6,.7} and set(ranges.q) == {.1,.25,.5}
    assert set(ranges.goal) == {"contact","recruitment"}
    assert set(ranges.CallType) == set(CALLS) and set(ranges.Context) == {"commuting","searching","after"}
    assert set(ranges.candidate) == {f"{rule}_{weight}" for rule in ("mean","geometric","softmin") for weight in WEIGHTS} | {"hard_min"}
    acoustic_cache, behavior_cache = {}, {}
    supported_rows = 0
    for row in ranges.itertuples(index=False):
        support = support_lookup[row.CallType,row.Context]
        assert row.group_supported == support.group_supported
        close([row.support_min_m,row.support_max_m],[support.support_min_m,support.support_max_m])
        assert row.Npenguins == 8 and row.VocalNcallsBefore == 0
        if not support.group_supported:
            assert row.limiter == "group_unsupported"
            for prefix in ("acoustic","behavior","joint"):
                assert getattr(row,prefix+"_status") == "unsupported"
                assert pd.isna(getattr(row,prefix+"_radius_m"))
                assert json.loads(getattr(row,prefix+"_pass_intervals")) == []
            continue
        supported_rows += 1
        lo,hi = support.support_min_m,support.support_max_m
        def afun(x):
            return integrated(parts_at(row.CallType,x,frozen),row.candidate)
        def bfun(x):
            x = np.atleast_1d(x)
            table = pd.DataFrame(dict(Context=row.Context,CallType=row.CallType,
                                     Distance=x,Npenguins=8,VocalNcallsBefore=0))
            p,s = q3_probabilities(table,model)
            return p @ s[:,1 if row.goal == "contact" else 2]
        akey = (row.CallType,row.Context,row.candidate,row.tau)
        bkey = (row.CallType,row.Context,row.goal,row.q)
        if akey not in acoustic_cache:
            acoustic_cache[akey] = first_range(afun,row.tau,lo,hi)
        if bkey not in behavior_cache:
            behavior_cache[bkey] = first_range(bfun,row.q,lo,hi)
        a,b = acoustic_cache[akey],behavior_cache[bkey]
        for prefix,expected,fun,threshold in (("acoustic",a,afun,row.tau),("behavior",b,bfun,row.q)):
            assert getattr(row,prefix+"_status") == expected[0], (prefix,row.CallType,row.Context,row.candidate,row.tau,row.q)
            close(getattr(row,prefix+"_radius_m"),expected[1],1e-6)
            intervals = json.loads(getattr(row,prefix+"_pass_intervals"))
            for left,right in intervals:
                assert lo-1e-7 <= left <= right <= hi+1e-7
                values = fun(np.linspace(left,right,7))
                assert np.all(values >= threshold-1e-9)
            later = json.loads(getattr(row,prefix+"_later_intervals"))
            assert later == (intervals if expected[0] == "below_near" else intervals[1:])
        if a[0] == "below_near" or b[0] == "below_near":
            expected_status,expected_radius = "below_near",np.nan
            expected_limiter = "both_below_near" if a[0] == b[0] else (
                "acoustic_below_near" if a[0] == "below_near" else "behavior_below_near")
        elif a[0] == b[0] == "right_censored":
            expected_status,expected_radius,expected_limiter = "right_censored",hi,"support_boundary"
        else:
            expected_status,expected_radius = "crossing",min(a[1],b[1])
            expected_limiter = "both" if abs(a[1]-b[1]) <= 1e-7 else ("acoustic" if a[1] < b[1] else "behavior")
        assert row.joint_status == expected_status
        close(row.joint_radius_m,expected_radius,1e-6)
        assert row.limiter == expected_limiter
        for left,right in json.loads(row.joint_pass_intervals):
            at = np.linspace(left,right,7)
            assert np.all(afun(at) >= row.tau-1e-9) and np.all(bfun(at) >= row.q-1e-9)
    summary = read_table(folder/"rule_summary.csv")
    assert len(summary) == 162
    for row in summary.itertuples(index=False):
        block = ranges[(ranges.CallType == row.CallType) & (ranges.Context == row.Context) &
            (ranges.goal == row.goal) & (ranges.tau == row.tau) & (ranges.q == row.q)]
        assert len(block) == row.n_rules == 10
        same = block.joint_radius_m.notna().all() and block.joint_radius_m.max()-block.joint_radius_m.min() <= 1e-7
        stopped = bool(same and set(block.limiter).issubset({"behavior","both"}))
        assert row.stop_acoustic_optimization == row.common_behavior_limit == stopped
        statuses = set(block.joint_status)
        expected_conclusion = ("unsupported_stratum" if statuses == {"unsupported"} else
            "all_rules_below_near" if statuses == {"below_near"} else
            "all_rules_pass_through_support" if statuses == {"right_censored"} else
            "rule_invariant_finite_boundary" if statuses == {"crossing"} and same else
            "rule_dependent_finite_boundary" if statuses == {"crossing"} else
            "rule_dependent_boundary_status")
        assert row.conclusion == expected_conclusion
        if row.all_finite_crossings:
            assert block.joint_status.eq("crossing").all()
    ranks = read_table(folder/"call_rankings.csv")
    for row in ranks.itertuples(index=False):
        if row.conclusion == "strict_rule_invariant_order":
            block = ranges[(ranges.Context == row.Context) & (ranges.goal == row.goal) & (ranges.tau == row.tau) & (ranges.q == row.q)]
            assert block.joint_status.eq("crossing").all()
            assert block.joint_radius_m.between(row.common_support_min_m-1e-7,row.common_support_max_m+1e-7).all()
            for _,g in block.groupby("candidate"):
                assert ">".join(g.sort_values("joint_radius_m",ascending=False).CallType) == row.order
    functions = read_table(folder/"functional_order.csv")
    assert len(functions) == 81
    for row in functions.itertuples(index=False):
        block = ranges[(ranges.CallType == row.CallType) & (ranges.Context == row.Context) & (ranges.tau == row.tau) & (ranges.q == row.q)]
        orders = []
        for _,group in block.groupby("candidate"):
            if not group.joint_status.eq("crossing").all():
                orders.append("undetermined")
                continue
            group = group.set_index("goal")
            delta = group.loc["contact","joint_radius_m"]-group.loc["recruitment","joint_radius_m"]
            orders.append("equal" if abs(delta) <= 1e-7 else "contact_longer" if delta > 0 else "recruitment_longer")
        stable = len(set(orders)) == 1 and "undetermined" not in orders
        assert row.finite_rule_invariant == stable
        assert row.conclusion == (orders[0] if stable else "undetermined_or_rule_dependent")
    return {"passed":True,"q3_export_rows_independently_replayed":len(exported),
            "envelope_requirements_forward_checked":len(requirement),"decision_rows_checked":len(ranges),
            "supported_decision_rows":supported_rows,"unsupported_rows":len(ranges)-supported_rows,
            "behavior_boundary_sets_cross_checked":len(behavior_cache),
            "range_check_scope":"frozen-parameter forward checks and independent dense log-grid/bracketed roots; not a general completeness proof for arbitrary functions"}


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--root",type=Path,default=ROOT/"results/q2/structure_decision")
    parser.add_argument("--protected",type=Path)
    parser.add_argument("--skip-inner-replay",action="store_true")
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    frame,frozen = source_frame(),parameters()
    result = {"passed":True,
        "structure":check_structure(args.root/"structure",frame,frozen_cues(frame,frozen),not args.skip_inner_replay),
        "decision":check_decision(args.root/"decision",frame,frozen),
        "protected_files_unchanged":check_protected(args.protected),
        "validator_sha256":digest(__file__),
        "scope":"Independent numerical and provenance checks; no production refit, new hearing calibration or confirmation-set inference"}
    path = args.out or args.root/"verification.json"
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8",newline="\n")
    print(json.dumps(result,ensure_ascii=False))


if __name__ == "__main__":
    main()
