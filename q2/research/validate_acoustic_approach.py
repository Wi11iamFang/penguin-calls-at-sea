"""Independent audit of the 23-event acoustic approach experiment.

Reuses established independent matrix/curve checks, never the implementation
under test. The old 81-event vocal OOF is deliberately not a replay reference.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from . import validate_structure_decision as independent

ROOT = Path(__file__).resolve().parents[2]
MODELS = ("compact", "free", "acoustic", "quadratic")
METHODS = (*MODELS,"global_rate","type_rate")
SEED = 2026112708
close = independent.close


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_csv(path):
    return pd.read_csv(path)


def source_frame():
    frame = read_csv(ROOT/"q2/research/data/behavior_inputs.csv").sort_values("source_row_1based").reset_index(drop=True)
    frame["observed"] = frame.ApproachYesNo.eq(1).astype(int)
    tracks = frame[frame.Type.eq("call")].set_index("expID").PlaybackTrack
    frame["pair_track"] = frame.expID.map(tracks).astype(str)
    assert (len(frame),frame.expID.nunique(),frame.pair_track.nunique()) == (278,139,28)
    assert frame.Type.value_counts().to_dict() == {"call":139,"control":139}
    assert frame.source_row_1based.tolist() == list(range(1,279))
    assert frame.observed.sum() == frame.loc[frame.Type.eq("call"),"observed"].sum() == 23
    assert frame.loc[frame.Type.eq("control"),"observed"].sum() == 0
    assert set(frame.ApproachYesNo) == {0,1}
    return frame


def average_precision(y, probability):
    """Non-interpolated AP with equal-score observations in the same group."""
    y = np.asarray(y,int)
    probability = np.asarray(probability,float)
    if not y.sum():
        return np.nan
    order = np.argsort(-probability,kind="stable")
    y,p = y[order],probability[order]
    ends = np.r_[np.flatnonzero(p[:-1] != p[1:]),len(p)-1]
    true_positive = np.cumsum(y)[ends]
    precision = true_positive/(ends+1)
    recall_gain = np.diff(np.r_[0,true_positive])/y.sum()
    return float(recall_gain @ precision)


def expected_scores(y, probability):
    y,p = np.asarray(y,int),np.asarray(probability,float)
    positive = y == 1
    brier = independent.row_loss(y,p,"brier")
    logloss = independent.row_loss(y,p,"log_loss")
    return dict(n=len(y),events=int(y.sum()),n_positive=int(positive.sum()),n_negative=int((~positive).sum()),
        brier=brier.mean(),log_loss=logloss.mean(),mean_prediction=p.mean(),observed_rate=y.mean(),
        calibration_bias=p.mean()-y.mean(),average_precision=average_precision(y,p),
        positive_brier=brier[positive].mean() if positive.any() else np.nan,
        negative_brier=brier[~positive].mean() if (~positive).any() else np.nan,
        positive_log_loss=logloss[positive].mean() if positive.any() else np.nan,
        negative_log_loss=logloss[~positive].mean() if (~positive).any() else np.nan,
        positive_brier_contribution=brier[positive].sum()/len(y),
        negative_brier_contribution=brier[~positive].sum()/len(y),
        positive_log_loss_contribution=logloss[positive].sum()/len(y),
        negative_log_loss_contribution=logloss[~positive].sum()/len(y))


def check_text_identity(folder, manifest):
    for name,expected in manifest.get("input_hashes",{}).items():
        path = Path(manifest["input_paths"][name])
        assert independent.digest(path) == expected, ("input",name)
    paths = []
    for name,expected in manifest.get("code_hashes",{}).items():
        path = ROOT/name
        assert independent.digest(path) == expected, ("code",name)
        paths.append(path)
    for name,expected in manifest.get("output_sha256",{}).items():
        path = folder/name
        assert independent.digest(path) == expected, ("output",name)
        paths.append(path)
    for path in paths:
        if path.suffix.lower() in (".csv",".json",".py",".md"):
            assert b"\r\n" not in path.read_bytes(), ("LF",str(path))


def check_nested(folder, frame, matrices, label, replay_inner=True):
    group = "expID" if label == "pair" else "pair_track"
    y = frame.observed.to_numpy(int)
    base = folder/label
    oof = read_csv(base/"oof.csv").sort_values("source_row_1based").reset_index(drop=True)
    assert len(oof) == len(frame) and not oof.source_row_1based.duplicated().any()
    for column in ("source_row_1based","expID","Type","CallType","Context","Distance","Npenguins","VocalNcallsBefore","observed"):
        np.testing.assert_array_equal(oof[column],frame[column])
    np.testing.assert_array_equal(oof.ApproachYesNo,frame.ApproachYesNo)
    np.testing.assert_array_equal(oof.original_net_vocal,frame.VocalYesNo)
    assert oof.original_net_vocal.sum() == 81
    fold_id = independent.groups_check(frame,read_csv(base/"outer_folds.csv"),group,5)
    np.testing.assert_array_equal(oof.outer_fold,fold_id)
    selections = read_csv(base/"selections.csv")
    tuning = read_csv(base/"inner_scores.csv")
    membership = read_csv(base/"inner_folds.csv")
    records = read_json(base/"outer_preprocessing.json")
    coefficients = read_csv(base/"coefficients.csv")
    assert len(records) == len(selections) == 20 and len(tuning) == 60
    assert not selections.duplicated(["method","outer_fold"]).any()
    assert not tuning.duplicated(["candidate","C","outer_fold"]).any()
    for outer in range(1,6):
        train,test = np.flatnonzero(fold_id != outer),np.flatnonzero(fold_id == outer)
        block = frame.iloc[train].reset_index(drop=True)
        inside = membership[membership.outer_fold.eq(outer)]
        assert set(inside.source_row_1based) == set(block.source_row_1based)
        assert not inside.source_row_1based.duplicated().any()
        splits = list(GroupKFold(4).split(block,groups=block[group]))
        for inner,(a,b) in enumerate(splits,1):
            assert set(block.iloc[b].source_row_1based) == set(inside.loc[inside.inner_fold.eq(inner),"source_row_1based"])
            assert not set(block.iloc[a].expID) & set(block.iloc[b].expID)
            assert set(y[train[a]]) == {0,1}
        global_rate = (y[train].sum()+.5)/(len(train)+1)
        close(oof.loc[test,"p_global_rate"],np.full(len(test),global_rate))
        for stimulus in ("call","control"):
            a = train[frame.iloc[train].Type.eq(stimulus)]
            b = test[frame.iloc[test].Type.eq(stimulus)]
            rate = (y[a].sum()+.5)/(len(a)+1)
            close(oof.loc[b,"p_type_rate"],np.full(len(b),rate))
        for method in MODELS:
            table = tuning[tuning.outer_fold.eq(outer) & tuning.candidate.eq(method)].copy()
            assert set(table.C) == {.1,1.,10.}
            if replay_inner:
                for row in table.itertuples(index=False):
                    prediction = np.zeros(len(train))
                    for a,b in splits:
                        scaler = StandardScaler().fit(matrices[method][train[a]])
                        model = LogisticRegression(C=float(row.C),solver="lbfgs",max_iter=3000,tol=1e-9,random_state=SEED)
                        model.fit(scaler.transform(matrices[method][train[a]]),y[train[a]])
                        prediction[b] = model.predict_proba(scaler.transform(matrices[method][train[b]]))[:,1]
                    close(row.inner_brier,independent.row_loss(y[train],prediction,"brier").mean(),1e-8)
                    close(row.inner_log_loss,independent.row_loss(y[train],prediction,"log_loss").mean(),1e-8)
            table["rounded"] = table.inner_brier.round(12)
            best = table.sort_values(["rounded","C"]).iloc[0]
            selected = selections[selections.outer_fold.eq(outer) & selections.method.eq(method)]
            assert len(selected) == 1 and selected.iloc[0].C == best.C
            record = next(r for r in records if r["method"] == method and r["outer_fold"] == outer)
            x = matrices[method]
            assert record["residualization"] == "none"
            assert tuple(record["feature_names"]) == independent.FEATURE_NAMES[method]
            assert record["feature_count"] == x.shape[1]
            assert record["behavior_coefficient_count_including_intercept"] == x.shape[1]+1
            scaler = StandardScaler().fit(x[train])
            close(record["scaler_mean"],scaler.mean_)
            close(record["scaler_scale"],scaler.scale_)
            coefficient = np.asarray(record["model_coefficients"])
            close(expit(scaler.transform(x[test])@coefficient+record["intercept"]),oof.loc[test,"p_"+method])
            saved = coefficients[coefficients.method.eq(method) & coefficients.outer_fold.eq(outer)].set_index("feature")
            assert set(saved.index) == {"intercept",*independent.FEATURE_NAMES[method]}
            close(saved.loc["intercept","standardized"],record["intercept"])
            close(saved.loc["intercept","unscaled"],record["intercept"]-coefficient@(scaler.mean_/scaler.scale_))
            close(saved.loc[list(independent.FEATURE_NAMES[method]),"standardized"],coefficient)
            close(saved.loc[list(independent.FEATURE_NAMES[method]),"unscaled"],coefficient/scaler.scale_)
    return oof, {"validation":label,"oof_rows":len(oof),"events":int(y.sum()),
                 "inner_models_replayed":240 if replay_inner else 0,"inner_score_tolerance":1e-8,
                 "train_only_rate_baselines_verified":True,"train_only_scaling_verified":20}


def check_scores_and_intervals(folder, frame, label, oof):
    base = folder/label
    group = "expID" if label == "pair" else "pair_track"
    scores = read_csv(base/"scores.csv")
    calibration = read_csv(base/"calibration.csv")
    contrasts = read_csv(base/"paired_differences.csv")
    references = read_csv(base/"rate_references.csv")
    assert len(scores) == 18 and not scores.duplicated(["method","subset"]).any()
    assert set(scores.method) == set(METHODS)
    assert len(contrasts) == 60
    y = frame.observed.to_numpy(int)
    for row in references.itertuples(index=False):
        train = ~oof.outer_fold.eq(row.outer_fold).to_numpy()
        assert row.reference in ("global_rate","type_rate")
        if row.reference == "global_rate":
            assert row.stratum == "all"
        else:
            assert row.stratum in ("call","control")
            train &= frame.Type.eq(row.stratum).to_numpy()
        assert (row.n_train,row.n_events) == (train.sum(),y[train].sum())
        close(row.probability,(y[train].sum()+.5)/(train.sum()+1))
    assert len(references) == 15
    assert not references.duplicated(["outer_fold","reference","stratum"]).any()
    rng = np.random.default_rng(SEED+(label == "track"))
    for subset in ("all","natural","control"):
        mask = np.ones(len(frame),bool) if subset == "all" else frame.Type.eq("call" if subset == "natural" else "control").to_numpy()
        outcomes = y[mask]
        for method in METHODS:
            p = oof.loc[mask,"p_"+method].to_numpy(float)
            assert np.isfinite(p).all() and np.all((p >= 0) & (p <= 1))
            row = scores[scores.method.eq(method) & scores.subset.eq(subset)].iloc[0]
            expected = expected_scores(outcomes,p)
            for name in ("n","events","n_positive","n_negative"):
                assert row[name] == expected[name]
            for name in ("brier","log_loss","mean_prediction","observed_rate","calibration_bias",
                         "positive_brier","negative_brier","positive_log_loss","negative_log_loss","average_precision"):
                close(row[name],expected[name])
            bins = np.minimum((p*5).astype(int),4)
            for k in range(5):
                cell = calibration[calibration.method.eq(method) & calibration.subset.eq(subset) & calibration.bin.eq(k)].iloc[0]
                chosen = bins == k
                assert cell.n == chosen.sum()
                close([cell.observed_rate,cell.mean_prediction],
                    [outcomes[chosen].mean() if chosen.any() else np.nan,p[chosen].mean() if chosen.any() else np.nan])
        if subset == "control":
            assert scores[scores.subset.eq(subset)].average_precision.isna().all()
        ids,codes = np.unique(frame.loc[mask,group].astype(str),return_inverse=True)
        rows = contrasts[contrasts.subset.eq(subset)]
        assert len(rows) == 20 and rows.draws.nunique() == 1
        draws = int(rows.draws.iloc[0])
        assert draws == 5000
        weights = rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=draws)
        denominator = weights @ np.bincount(codes)
        for row in rows.itertuples(index=False):
            difference = (independent.row_loss(outcomes,oof.loc[mask,"p_"+row.method].to_numpy(),row.metric)
                          -independent.row_loss(outcomes,oof.loc[mask,"p_"+row.reference].to_numpy(),row.metric))
            simulated = weights @ np.bincount(codes,weights=difference,minlength=len(ids)) / denominator
            close([row.difference,row.lower,row.upper],[difference.mean(),*np.quantile(simulated,[.025,.975])],1e-9)
    contrasts["validation"] = label
    scores["validation"] = label
    return scores,contrasts,references


def check_decision(folder, comparisons):
    decision = read_json(folder/"decision.json")
    values = {}
    for label in ("pair","track"):
        block = comparisons[comparisons.validation.eq(label) & comparisons.subset.eq("natural")]
        primary = block[block.method.eq("acoustic") & block.reference.eq("compact")]
        brier = primary[primary.metric.eq("brier")].iloc[0]
        logloss = primary[primary.metric.eq("log_loss")].iloc[0]
        rate = block[block.method.eq("acoustic") & block.reference.eq("type_rate") & block.metric.eq("brier")].iloc[0]
        values[label] = {"difference":float(brier.difference),"lower":float(brier.lower),"upper":float(brier.upper),
                         "log_loss_difference":float(logloss.difference),"acoustic_minus_type_rate_brier":float(rate.difference)}
    pair,track = values["pair"],values["track"]
    clear = (pair["difference"] <= -.002 and pair["upper"] < 0 and track["difference"] < 0
             and all(x["log_loss_difference"] <= 0 for x in values.values())
             and all(x["acoustic_minus_type_rate_brier"] <= 0 for x in values.values()))
    maintain = (all(x["upper"] <= .002 for x in values.values())
                and all(x["log_loss_difference"] <= 0 for x in values.values()))
    assert decision["clear_exploratory_gain"] == bool(clear)
    assert decision["precision_maintenance_satisfied"] == bool(maintain)
    assert decision["clear_gain_status"] == ("satisfied" if clear else "not_satisfied")
    if any(x["difference"] > .002 or x["log_loss_difference"] > 0 for x in values.values()):
        maintenance_status = "not_satisfied_with_cost"
    else:
        maintenance_status = "satisfied" if maintain else "uncertain"
    assert decision["precision_maintenance_status"] == maintenance_status
    assert decision["practical_brier_gain"] == decision["practical_brier_tolerance"] == .002
    assert decision["target"] == "ApproachYesNo == 1" and decision["total_events"] == 23
    assert decision["primary_scoring_subset"] == "natural"
    assert not decision["changed_production_model"] and not decision["unconditional_adoption_recommended"]
    assert not decision["Q3_joint_replacement_tested"] and not decision["old_net_vocal_conclusion_changed"]
    for row in decision["checks"]:
        expected = values[row["validation"]]
        close([row["brier_difference"],row["brier_lower"],row["brier_upper"],row["log_loss_difference"],row["brier_vs_type_rate"]],
              [expected["difference"],expected["lower"],expected["upper"],expected["log_loss_difference"],expected["acoustic_minus_type_rate_brier"]])
    criteria = {"both_validation_schemes_available":True,
        "pair_natural_brier_gain_at_least_margin":pair["difference"] <= -.002,
        "pair_natural_brier_interval_upper_below_zero":pair["upper"] < 0,
        "track_natural_brier_improves":track["difference"] < 0,
        "both_natural_log_losses_not_worse":all(x["log_loss_difference"] <= 0 for x in values.values()),
        "both_natural_briers_not_above_type_rate":all(x["acoustic_minus_type_rate_brier"] <= 0 for x in values.values())}
    assert decision["clear_gain_criteria"] == criteria
    return {"clear_exploratory_gain":bool(clear),"precision_maintenance_satisfied":bool(maintain),
            "primary_natural_voice_contrasts":values,
            "clear_gain_status":decision["clear_gain_status"],
            "precision_maintenance_status":decision["precision_maintenance_status"]}


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/"results/q2/acoustic_approach")
    parser.add_argument("--protected",type=Path)
    parser.add_argument("--skip-inner-replay",action="store_true")
    args = parser.parse_args()
    folder = args.out
    manifest = read_json(folder/"manifest.json")
    check_text_identity(folder,manifest)
    protocol = ROOT/"q2/research/ACOUSTIC_APPROACH_PROTOCOL.md"
    assert Path(manifest["input_paths"]["protocol"]).resolve() == protocol.resolve()
    assert manifest["input_hashes"]["protocol"] == independent.digest(protocol)
    assert set(manifest["C_values"]) == {.1,1.,10.}
    assert tuple(manifest["fitted_methods"]) == MODELS and tuple(manifest["scoring_methods"]) == METHODS
    assert manifest["validation"] == "both" and manifest["bootstrap_draws"] == 5000
    assert manifest["target"] == "ApproachYesNo == 1"
    assert (manifest["events"],manifest["natural_events"],manifest["control_events"]) == (23,23,0)
    assert (manifest["rows"],manifest["pairs"],manifest["natural_tracks"]) == (278,139,28)
    assert manifest["primary_scoring_subset"] == "natural" and manifest["inner_selection_metric"] == "all_stimulus_brier"
    assert not manifest["old_net_vocal_replay_required"] and not manifest["changed_production_model"]
    assert not manifest["rate_references_used_for_model_selection"]
    audit = read_json(folder/"data_audit.json")
    assert (audit["events"],audit["natural_events"],audit["control_events"],audit["original_net_vocal_events"]) == (23,23,0,81)
    assert not audit["approach_time_used_for_target"] and not audit["changed_source_flags"]
    frame = source_frame()
    cues = independent.frozen_cues(frame,independent.parameters())
    matrices = independent.designs(frame,cues)
    frozen_table = read_csv(folder/"frozen_cue_values.csv").sort_values("source_row_1based")
    close(frozen_table[["M7_"+metric for metric in independent.METRICS]],cues)
    close(frozen_table.acoustic,cues.mean(axis=1))
    close(frozen_table.quadratic,matrices["quadratic"][:,-1])
    np.testing.assert_array_equal(frozen_table.observed,frame.observed)
    np.testing.assert_array_equal(frozen_table.original_net_vocal,frame.VocalYesNo)
    validations,score_tables,comparisons,rate_tables = [],[],[],[]
    for label in ("pair","track"):
        oof,record = check_nested(folder,frame,matrices,label,not args.skip_inner_replay)
        scores,difference,rates = check_scores_and_intervals(folder,frame,label,oof)
        rates["validation"] = label
        score_tables.append(scores)
        comparisons.append(difference)
        rate_tables.append(rates)
        validations.append(record)
    for name,blocks,keys in [("scores",score_tables,["validation","subset","method"]),
                            ("paired_differences",comparisons,["validation","subset","method","reference","metric"]),
                            ("rate_references",rate_tables,["validation","outer_fold","reference","stratum"])]:
        actual = read_csv(folder/(name+".csv")).sort_values(keys).reset_index(drop=True)
        expected = pd.concat(blocks,ignore_index=True).sort_values(keys).reset_index(drop=True)
        pd.testing.assert_frame_equal(actual,expected,check_dtype=False,check_exact=False,atol=1e-10,rtol=0)
    combined = pd.concat(comparisons,ignore_index=True)
    result = {"passed":True,"target":"ApproachYesNo == 1","events":23,"natural_events":23,"control_events":0,
              "validations":validations,"decision":check_decision(folder,combined),
              "average_precision_zero_positive_is_undefined":True,
              "protected_files_unchanged":independent.check_protected(args.protected),
              "validator_sha256":independent.digest(__file__),
              "scope":"Independent nested replay, train-only priors and proper scoring; fixed-OOF uncertainty, not new-sample confirmation or an old vocal-target replay"}
    (folder/"verification.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8",newline="\n")
    print(json.dumps(result,ensure_ascii=False))


if __name__ == "__main__":
    main()
