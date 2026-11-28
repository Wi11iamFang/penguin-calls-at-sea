"""Independent audit of the user-selected acoustic branch mainline.

The source performance evidence remains locked. Full-data fitting is checked
only as a selected-model fit, never as a new estimate of held-out performance.
"""
import argparse
import csv
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from . import validate_acoustic_approach as approach_audit
from . import validate_structure_decision as independent

ROOT = Path(__file__).resolve().parents[2]
SEED = 2026112708
close = independent.close


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_csv(path):
    return pd.read_csv(path)


def policy_check(policy_path):
    policy = read_json(policy_path)
    assert policy["selected_method"] == "acoustic"
    assert policy["target"] == "ApproachYesNo == 1" and policy["target_events"] == 23
    assert policy["decision_basis"] == "explicit_user_preference_for_acoustically_grounded_structure"
    assert policy["selection_scope"] == "research_branch_binary_approach_mainline"
    assert not policy["predictive_gain_proven"] and policy["precision_maintenance_status"] == "uncertain"
    for key in ("main_updated","q3_joint_replaced","q4_radius_updated"):
        assert not policy[key]
    evidence = ROOT/policy["validated_run_manifest"]
    decision = ROOT/policy["validation_decision"]
    assert independent.digest(evidence) == policy["validated_run_manifest_sha256"]
    assert independent.digest(decision) == policy["validation_decision_sha256"]
    prior = read_json(decision)
    assert not prior["clear_exploratory_gain"]
    assert prior["precision_maintenance_status"] == "uncertain"
    assert set(policy["full_training_fit"]["C_values"]) == {.1,1.,10.}
    assert policy["full_training_fit"]["model_fits"] == "selected_acoustic_only"
    return policy


def check_identity(folder, manifest):
    for key,expected in manifest.get("input_hashes",{}).items():
        path = Path(manifest["input_paths"][key])
        assert independent.digest(path) == expected, ("input",key)
    for key,expected in manifest.get("code_hashes",{}).items():
        assert independent.digest(ROOT/key) == expected, ("code",key)
    for key,expected in manifest.get("evidence_hashes",{}).items():
        relative = Path(key)
        assert not relative.is_absolute() and ".." not in relative.parts
        assert "\\" not in key, ("portable evidence path",key)
        assert independent.digest(ROOT/relative) == expected, ("locked source evidence",key)
    for key,expected in manifest.get("output_sha256",{}).items():
        path = folder/key
        assert independent.digest(path) == expected, ("output",key)
        if path.suffix.lower() in (".json",".csv",".md"):
            assert b"\r\n" not in path.read_bytes(), ("LF",key)


def selected_design(frame):
    frozen = independent.parameters()
    cues = independent.frozen_cues(frame,frozen)
    return independent.designs(frame,cues)["acoustic"],cues


def protect_files(path):
    if path is None:
        return None
    snapshot = read_json(path)
    allowed = set(snapshot.get("allowed_document_updates",[]))
    # The policy authorizes only these two existing adoption narratives.
    assert allowed <= {"q2/research/ACOUSTIC_APPROACH_REPORT.md","results/q2/acoustic_approach/README.md"}
    changed_allowed = set()
    unchanged = 0
    for name,expected in snapshot["files"].items():
        if independent.digest(ROOT/name) != expected:
            assert name in allowed, ("protected historical file",name)
            changed_allowed.add(name)
        else:
            unchanged += 1
    # The snapshot may intentionally exclude the two editable narratives.
    # Compare those with the recorded base commit, not with mutable HEAD or
    # the current index; staged and unstaged edits must be visible alike.
    for name in allowed:
        baseline = subprocess.check_output(["git","show",snapshot["base_commit"]+":"+name],cwd=ROOT)
        if (ROOT/name).read_bytes() != baseline:
            changed_allowed.add(name)
    return {"unchanged_files":unchanged,"allowed_document_changes":sorted(changed_allowed),
            "allowed_document_comparison_base_commit":snapshot["base_commit"],
            "all_numerical_inputs_outputs_and_q3_preserved":True}


def fit_once(matrix, y, train, test, C):
    # Match the floating-point layout used by the frozen selected-model path;
    # the row-local features themselves were assembled independently above.
    a = np.asfortranarray(matrix[train])
    b = np.asfortranarray(matrix[test])
    scaler = StandardScaler().fit(a)
    model = LogisticRegression(C=float(C),solver="lbfgs",max_iter=3000,
                               tol=1e-9,random_state=SEED)
    model.fit(scaler.transform(a),y[train])
    return model.predict_proba(scaler.transform(b))[:,1],scaler,model


def check_final_parameters(frame, matrix, saved, fitted, selected_C):
    assert tuple(saved["feature_names"]) == independent.FEATURE_NAMES["acoustic"]
    assert saved["feature_count"] == 11 and saved["behavior_coefficient_count_including_intercept"] == 12
    assert saved["residualization"] == "none"
    y = frame.observed.to_numpy(int)
    indices = np.arange(len(frame))
    prediction,scaler,model = fit_once(matrix,y,indices,indices,selected_C)
    close(saved["scaler_mean"],scaler.mean_)
    close(saved["scaler_scale"],scaler.scale_)
    close(saved["model_coefficients"],model.coef_[0],1e-6)
    close(saved["intercept"],model.intercept_[0],1e-6)
    reconstructed = expit(scaler.transform(matrix)@np.asarray(saved["model_coefficients"])+saved["intercept"])
    close(fitted,reconstructed)
    close(fitted,prediction,1e-8)
    return {"selected_C":float(selected_C),"behavior_coefficient_count_including_intercept":12,
            "train_scaler_independently_verified":True,"final_fit_independently_replayed":True,
            "final_fit_prediction_replay_absolute_tolerance":1e-8,
            "maximum_final_fit_prediction_difference":float(np.max(abs(prediction-np.asarray(fitted))))}


def csv_rows(path):
    with Path(path).open(encoding="utf-8-sig",newline="") as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames,list(reader)


def check_selected_exports(folder, policy):
    evidence = ROOT/Path(policy["validated_run_manifest"]).parent
    fields,selected = csv_rows(folder/"selected_oof.csv")
    assert len(selected) == 556
    assert [name for name in fields if name.startswith("p_")] == ["p_acoustic"]
    originals = {}
    for label in ("pair","track"):
        _,rows = csv_rows(evidence/label/"oof.csv")
        originals[label] = {r["source_row_1based"]:r for r in rows}
    seen = set()
    for row in selected:
        key = row["validation"],row["source_row_1based"]
        assert row["method"] == "acoustic" and key not in seen
        seen.add(key)
        reference = originals[key[0]][key[1]]
        for name,value in reference.items():
            if name.startswith("p_") and name != "p_acoustic":
                assert name not in fields
                continue
            assert row[name] == value, ("selected OOF source string",key,name)
    _,old_scores = csv_rows(evidence/"scores.csv")
    expected = {(r["validation"],r["subset"]):r for r in old_scores if r["method"] == "acoustic"}
    score_fields,scores = csv_rows(folder/"selected_scores.csv")
    assert len(scores) == len(expected) == 6
    for row in scores:
        assert row["method"] == "acoustic"
        source = expected[row["validation"],row["subset"]]
        assert set(score_fields) == set(source)
        assert row == source
    calibration_path = folder/"selected_calibration.csv"
    calibration_count = 0
    if calibration_path.exists():
        _,rows = csv_rows(calibration_path)
        calibration_count = len(rows)
        assert calibration_count == 30
        calibration = {}
        for label in ("pair","track"):
            _,source = csv_rows(evidence/label/"calibration.csv")
            for r in source:
                if r["method"] == "acoustic":
                    calibration[label,r["subset"],r["bin"]] = r
        for r in rows:
            expected_row = calibration[r["validation"],r["subset"],r["bin"]]
            for key,value in expected_row.items():
                assert r[key] == value, ("selected calibration source string",key)
    return {"selected_oof_rows":len(selected),"selected_score_rows":len(scores),
            "selected_calibration_rows":calibration_count,"source_values_preserved_as_csv_strings":True,
            "historical_predictive_gain_proven":False,"historical_precision_maintenance_status":"uncertain"}


def check_full_training_cv(folder, frame, matrix):
    y = frame.observed.to_numpy(int)
    oof = read_csv(folder/"full_training_oof.csv")
    tuning = read_csv(folder/"full_training_tuning.csv")
    fold_scores = read_csv(folder/"full_training_fold_scores.csv")
    records = read_json(folder/"full_training_preprocessing.json")
    assert len(tuning) == 3 and len(fold_scores) == len(records) == 15
    assert len(oof) == 834 and set(oof.C) == {.1,1.,10.}
    assert set(tuning.candidate) == {"acoustic"} and set(tuning.C) == {.1,1.,10.}
    assert set(fold_scores.candidate) == set(oof.candidate) == {"acoustic"}
    expected_scope = "full_training_C_selection_not_new_outer_validation"
    assert set(tuning.scope) == set(fold_scores.scope) == set(oof.scope) == {expected_scope}
    row_key = "source_row_1based" if "source_row_1based" in oof else "source_row"
    assert not oof.duplicated(["C",row_key]).any()
    splits = list(GroupKFold(5).split(frame,groups=frame.expID))
    expected_assignment = np.zeros(len(frame),int)
    for fold,(_,test) in enumerate(splits,1):
        expected_assignment[test] = fold
    maximum_prediction_delta = 0.
    for C in (.1,1.,10.):
        saved = oof[oof.C.eq(C)].sort_values(row_key).reset_index(drop=True)
        np.testing.assert_array_equal(saved[row_key],frame.source_row_1based)
        np.testing.assert_array_equal(saved.expID,frame.expID)
        np.testing.assert_array_equal(saved.observed,frame.observed)
        np.testing.assert_array_equal(saved.fold,expected_assignment)
        recomputed = np.zeros(len(frame))
        for fold,(train,test) in enumerate(splits,1):
            assert not set(frame.iloc[train].expID) & set(frame.iloc[test].expID)
            predicted,scaler,model = fit_once(matrix,y,train,test,C)
            recomputed[test] = predicted
            record = next(r for r in records if r["C"] == C and r["fold"] == fold)
            assert record["selected_method"] == "acoustic"
            assert record["train_source_rows"] == frame.iloc[train].source_row_1based.tolist()
            assert record["test_source_rows"] == frame.iloc[test].source_row_1based.tolist()
            assert tuple(record["feature_names"]) == independent.FEATURE_NAMES["acoustic"]
            assert record["residualization"] == "none"
            close(record["scaler_mean"],scaler.mean_)
            close(record["scaler_scale"],scaler.scale_)
            reconstructed = expit(scaler.transform(matrix[test])@np.asarray(record["model_coefficients"])+record["intercept"])
            close(reconstructed,saved.loc[test,"p_acoustic"])
            close(predicted,saved.loc[test,"p_acoustic"],1e-8)
            row = fold_scores[fold_scores.C.eq(C) & fold_scores.fold.eq(fold)].iloc[0]
            assert (row.n_train,row.n_validation,row.events_train,row.events_validation) == (len(train),len(test),y[train].sum(),y[test].sum())
            close(row.brier,independent.row_loss(y[test],saved.loc[test,"p_acoustic"].to_numpy(),"brier").mean())
            close(row.log_loss,independent.row_loss(y[test],saved.loc[test,"p_acoustic"].to_numpy(),"log_loss").mean())
        row = tuning[tuning.C.eq(C)].iloc[0]
        assert (row.n_inner_scored,row.n_inner_groups) == (278,139)
        close(row.inner_brier,independent.row_loss(y,saved.p_acoustic.to_numpy(),"brier").mean())
        close(row.inner_log_loss,independent.row_loss(y,saved.p_acoustic.to_numpy(),"log_loss").mean())
        close(row.inner_brier,independent.row_loss(y,recomputed,"brier").mean(),1e-8)
        maximum_prediction_delta = max(maximum_prediction_delta,float(np.max(abs(recomputed-saved.p_acoustic.to_numpy()))))
    tuning["rounded"] = tuning.inner_brier.round(12)
    best = tuning.sort_values(["rounded","C"]).iloc[0]
    assert tuning.selected.astype(bool).sum() == 1
    assert float(tuning.loc[tuning.selected.astype(bool),"C"].iloc[0]) == best.C
    return float(best.C),{"selected_method":"acoustic","grouped_C_validation_fits_replayed":15,
        "C_values":[.1,1.,10.],"maximum_C_validation_prediction_difference":maximum_prediction_delta,
        "hyperparameter_selection_scope":"full-data five-fold grouped tuning; not new independent performance"}


def check_main_compatibility_record(folder):
    path = folder/"main_compatibility.json"
    record = read_json(path)
    assert record["passed"] and record["branch_already_contains_checked_main"]
    assert not record["main_updated"] and not record["joint_model_replaced"] and not record["q3_code_changed_by_adoption"]
    assert record["current_probability_interface_compatible"] and record["standalone_binary_probability_is_not_a_joint_marginal"]
    assert record["binary_and_joint_approach_definition"] == "ApproachYesNo == 1" and record["approach_events"] == 23
    assert len(record["core_files"]) == 8
    for entry in record["core_files"]:
        assert entry["same_blob"]
        for commit in (record["main_commit"],record["previous_main"]):
            expected = subprocess.check_output(["git","rev-parse",commit+":"+entry["path"]],cwd=ROOT).decode().strip()
            assert expected == entry["blob_sha"], ("checked main blob",entry["path"])
    exported = read_csv(ROOT/"results/q3/q4_conditional_probabilities.csv")
    probabilities,states = independent.q3_probabilities(exported,read_json(ROOT/"results/q3/joint_model.json"))
    assert len(exported) == record["q4_rows"] == 480 and record["time_terminal_rows"] == 108
    close(probabilities @ states[:,2],exported.p_approach,1e-12)
    assert record["approach_marginal_max_error"] < 1e-12 and record["shared_time_joint_p60_max_error"] < 1e-12
    return {"record_sha256":independent.digest(path),"checked_main_commit":record["main_commit"],
            "core_main_blob_identities_verified":8,"current_Q3_approach_nodes_replayed":480,
            "standalone_binary_does_not_replace_joint_marginal":True}


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--root",type=Path,default=ROOT/"results/q2/acoustic_mainline")
    parser.add_argument("--policy",type=Path,default=ROOT/"q2/research/approach_mainline.json")
    parser.add_argument("--protected",type=Path)
    args = parser.parse_args()
    folder = args.root
    policy = policy_check(args.policy)
    manifest = read_json(folder/"manifest.json")
    check_identity(folder,manifest)
    assert manifest["selected_method"] == "acoustic" and manifest["target"] == "ApproachYesNo == 1"
    assert manifest["policy_sha256"] == independent.digest(args.policy)
    assert (manifest["rows"],manifest["events"]) == (278,23)
    assert not manifest["nested_OOF_recomputed"] and manifest["original_evidence_unchanged"]
    assert manifest["fitted_methods"] == ["acoustic"]
    assert manifest["full_training_tuning_folds"] == 5
    assert manifest["full_training_tuning_model_fits"] == 15 and manifest["final_model_fits"] == 1
    assert not manifest["predictive_gain_proven"] and manifest["precision_maintenance_status"] == "uncertain"
    for key in ("main_updated","Q3_joint_replaced","Q4_radius_updated"):
        assert not manifest[key]
    exported = check_selected_exports(folder,policy)
    frame = approach_audit.source_frame()
    matrix,cues = selected_design(frame)
    C,cv_check = check_full_training_cv(folder,frame,matrix)
    assert C == manifest["final_C"]
    artifact = read_json(folder/"final_model.json")
    assert artifact["selected_method"] == "acoustic" and artifact["target"] == "ApproachYesNo == 1"
    assert artifact["C"] == C and artifact["policy_sha256"] == independent.digest(args.policy)
    assert (artifact["training_rows"],artifact["training_events"]) == (278,23)
    assert artifact["fit_scope"] == "full_training_fit_not_out_of_sample_evaluation"
    assert artifact["C_selection_scope"] == "full_training_C_selection_not_new_outer_validation"
    assert not artifact["predictive_gain_proven"] and not artifact["Q3_joint_replaced"] and not artifact["Q4_radius_updated"]
    assert artifact["frozen_M7"] == {"sha256":independent.digest(ROOT/"results/q2/fusion/fitted_parameters.json"),
        "model_id":"M7","curve_count":9,"parameter_count":27,"support_m":[4,256]}
    assert artifact["acoustic_input_domain_m"] == [4,256] and artifact["raw_control_acoustic_input"] == 0
    close(artifact["behavior_training_global_distance_m"],[frame.Distance.min(),frame.Distance.max()])
    assert artifact["behavior_support_note"]
    training = read_csv(folder/"training_predictions.csv").sort_values("source_row_1based").reset_index(drop=True)
    assert len(training) == 278 and not training.source_row_1based.duplicated().any()
    for key in ("source_row_1based","expID","Type","CallType","Context","Distance","Npenguins","VocalNcallsBefore","observed"):
        np.testing.assert_array_equal(training[key],frame[key])
    assert set(training.prediction_scope) == {"full_training_in_sample"}
    final_check = check_final_parameters(frame,matrix,artifact,training.p_acoustic,C)
    selection = read_json(folder/"selection.json")
    assert selection["selected_method"] == "acoustic" and selection["final_C"] == C
    for key in ("decision_basis","selection_scope","predictive_gain_proven","precision_maintenance_status",
                "validated_run_manifest_sha256","validation_decision_sha256"):
        assert selection[key] == policy[key]
    assert selection["fitted_methods"] == ["acoustic"] and selection["full_training_tuning_model_fits"] == 15 and selection["final_model_fits"] == 1
    for key in ("main_updated","Q3_joint_replaced","Q4_radius_updated"):
        assert not selection[key]
    result = {"passed":True,"policy_and_original_evidence_locked":True,"selected_exports":exported,
        "selected_only_training_records_verified":True,"full_training_C_selection":cv_check,
        "final_model":final_check,"production_and_history_protection":protect_files(args.protected),
        "main_compatibility_record":check_main_compatibility_record(folder),
        "validator_sha256":independent.digest(__file__),
        "scope":"user-selected research-branch model; original held-out evidence unchanged; 15 tuning fits plus final fit independently replayed, no new generalization or predictive-gain claim"}
    (folder/"verification.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8",newline="\n")
    print(json.dumps(result,ensure_ascii=False))


if __name__ == "__main__":
    main()
