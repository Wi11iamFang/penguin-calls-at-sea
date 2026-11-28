"""Selected acoustic approach model for branch use, with locked prior evidence.

Saved nested OOF results are exported without recomputation. Full-training
five-fold C selection and the final fit train only the selected acoustic model;
their scores are tuning records, not a new external performance evaluation.
"""
import argparse
import csv
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.special import expit

from . import acoustic_approach as a
from . import functional as f
from . import structure as s

ROOT = Path(__file__).resolve().parents[2]
POLICY = Path(__file__).with_name("approach_mainline.json")
DEFAULT_OUT = ROOT/"results/q2/acoustic_mainline"
SELECTED = "acoustic"
TARGET = "ApproachYesNo == 1"
TUNING_SCOPE = "full_training_C_selection_not_new_outer_validation"


def _repo_path(root, relative):
    value = Path(relative)
    if value.is_absolute():
        raise ValueError("Expected a repository-relative evidence path")
    result = (Path(root)/value).resolve()
    if not result.is_relative_to(Path(root).resolve()):
        raise ValueError("Evidence path escapes the repository")
    return result


def load_selection(policy_path=POLICY, root=ROOT):
    """Fail closed on changed evidence, a different method or a different task."""
    root, policy_path = Path(root).resolve(), Path(policy_path).resolve()
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    if policy.get("selected_method") != SELECTED or policy.get("target") != TARGET:
        raise ValueError("Only the explicitly selected acoustic approach route is supported")
    if policy.get("target_events") != 23 or policy.get("selection_scope") != "research_branch_binary_approach_mainline":
        raise ValueError("Wrong selected target or adoption scope")
    training = policy.get("full_training_fit", {})
    if training.get("C_values") != list(f.CS) or training.get("model_fits") != "selected_acoustic_only":
        raise ValueError("The approved fit must retain the fixed C set and selected-only route")
    if training.get("selection") != "five_grouped_pair_folds_all_stimulus_Brier_then_existing_tie_rule":
        raise ValueError("Unexpected full-training tuning rule")
    locks = {policy_path: f.sha(policy_path)}
    paths = {}
    for field in ("validated_run_manifest", "validation_decision"):
        path = _repo_path(root, policy[field])
        digest = f.sha(path)
        if digest != policy[field+"_sha256"]:
            raise ValueError(f"Approved evidence hash mismatch: {field}")
        paths[field] = path
        locks[path] = digest
    manifest = json.loads(paths["validated_run_manifest"].read_text(encoding="utf-8"))
    decision = json.loads(paths["validation_decision"].read_text(encoding="utf-8"))
    if (manifest.get("target"), manifest.get("events"), manifest.get("validation")) != (TARGET, 23, "both"):
        raise ValueError("The selected evidence is not the verified two-scheme approach experiment")
    if decision.get("target") != TARGET or decision.get("total_events") != 23:
        raise ValueError("Decision target mismatch")
    if policy.get("predictive_gain_proven") != decision.get("clear_exploratory_gain") or \
       policy.get("precision_maintenance_status") != decision.get("precision_maintenance_status"):
        raise ValueError("Selection policy misstates the validation conclusion")
    if any(policy.get(field) is not False for field in ("main_updated", "q3_joint_replaced", "q4_radius_updated")):
        raise ValueError("This entry point is limited to the research branch binary model")
    run_folder = paths["validated_run_manifest"].parent
    inputs = dict(behavior_inputs=root/"q2/research/data/behavior_inputs.csv",
        source_manifest=root/"q2/research/data/source.json",
        frozen_curve_parameters=root/"results/q2/fusion/fitted_parameters.json",
        protocol=root/"q2/research/ACOUSTIC_APPROACH_PROTOCOL.md")
    if set(manifest["input_hashes"]) != set(inputs):
        raise ValueError("Unexpected validated input inventory")
    for name, path in inputs.items():
        digest = f.sha(path)
        if digest != manifest["input_hashes"][name]:
            raise ValueError(f"Validated input hash mismatch: {name}")
        locks[path] = digest
    for relative, expected in manifest["code_hashes"].items():
        path = _repo_path(root, relative)
        digest = f.sha(path)
        if digest != expected:
            raise ValueError(f"Validated fitting code changed: {relative}")
        locks[path] = digest
    for relative, expected in manifest["output_sha256"].items():
        path = _repo_path(run_folder, relative)
        digest = f.sha(path)
        if digest != expected:
            raise ValueError(f"Validated output hash mismatch: {relative}")
        locks[path] = digest
    verification_path = run_folder/"verification.json"
    verification = json.loads(verification_path.read_text(encoding="utf-8"))
    if verification.get("passed") is not True or verification.get("target") != TARGET or verification.get("events") != 23:
        raise ValueError("Independent approach verification is missing or unsuccessful")
    if verification["decision"]["clear_exploratory_gain"] != decision["clear_exploratory_gain"] or \
       verification["decision"]["precision_maintenance_status"] != decision["precision_maintenance_status"]:
        raise ValueError("Independent verification and decision disagree")
    checker = root/"q2/research/validate_acoustic_approach.py"
    if f.sha(checker) != verification["validator_sha256"]:
        raise ValueError("The independent verification code identity changed")
    locks[checker], locks[verification_path] = f.sha(checker), f.sha(verification_path)
    return dict(policy=policy, manifest=manifest, decision=decision, verification=verification,
                run_folder=run_folder, inputs=inputs, locks=locks)


def _read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        return list(reader.fieldnames or []), list(reader)


def _write_csv(path, fields, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def export_selected(selection, out):
    """Select raw CSV strings: exported evidence keeps every source decimal."""
    run_folder, out = selection["run_folder"], Path(out)
    out.mkdir(parents=True, exist_ok=True)
    selected_oof, selected_calibration = [], []
    oof_fields = calibration_fields = None
    for label in ("pair", "track"):
        fields, rows = _read_csv(run_folder/label/"oof.csv")
        keep = [field for field in fields if not field.startswith("p_") or field == "p_acoustic"]
        if "p_acoustic" not in keep or len(rows) != 278:
            raise ValueError("Incomplete selected nested OOF evidence")
        if oof_fields is not None and keep != oof_fields:
            raise ValueError("Validation schemes have inconsistent OOF schemas")
        oof_fields = keep
        selected_oof.extend(dict(validation=label, method=SELECTED, **{key: row[key] for key in keep}) for row in rows)
        fields, rows = _read_csv(run_folder/label/"calibration.csv")
        if calibration_fields is not None and fields != calibration_fields:
            raise ValueError("Validation schemes have inconsistent calibration schemas")
        calibration_fields = fields
        selected_calibration.extend(dict(validation=label, **row) for row in rows if row["method"] == SELECTED)
    _write_csv(out/"selected_oof.csv", ["validation", "method", *oof_fields], selected_oof)
    fields, rows = _read_csv(run_folder/"scores.csv")
    selected_scores = [row for row in rows if row["method"] == SELECTED]
    if {(row["validation"], row["subset"]) for row in selected_scores} != {
            (validation, subset) for validation in ("pair", "track") for subset in ("all", "natural", "control")} or len(selected_scores) != 6:
        raise ValueError("Incomplete selected score inventory")
    _write_csv(out/"selected_scores.csv", fields, selected_scores)
    _write_csv(out/"selected_calibration.csv", ["validation", *calibration_fields], selected_calibration)
    return dict(selected_oof_rows=len(selected_oof), selected_score_rows=len(selected_scores),
                selected_calibration_rows=len(selected_calibration), source_numeric_strings_preserved=True,
                recomputed_nested_oof=False)


def select_C(frame, cues):
    """Fit only acoustic in 5 pair folds per C; use all-stimulus Brier to tune."""
    y = frame.observed.to_numpy(int)
    splits = f.make_splits(frame, "expID", n_splits=5)
    summaries, fold_scores, predictions, preprocessing = [], [], [], []
    for C in f.CS:
        oof = np.full(len(frame), np.nan)
        for fold, (train, test) in enumerate(splits, 1):
            left, right = frame.iloc[train], frame.iloc[test]
            probability, details = s.fit_predict(left, right, y[train], cues[train], cues[test], SELECTED, C)
            oof[test] = probability
            fold_scores.append(dict(candidate=SELECTED, C=float(C), fold=fold,
                n_train=len(train), n_validation=len(test), events_train=int(y[train].sum()),
                events_validation=int(y[test].sum()), train_groups=int(left.expID.nunique()),
                validation_groups=int(right.expID.nunique()), brier=float(np.mean((probability-y[test])**2)),
                log_loss=f.binary_log_loss(y[test], probability), scope=TUNING_SCOPE))
            preprocessing.append(dict(C=float(C), fold=fold, selected_method=SELECTED,
                train_source_rows=left.source_row_1based.astype(int).tolist(),
                test_source_rows=right.source_row_1based.astype(int).tolist(), **details))
            for i, probability in zip(test, probability):
                row = frame.iloc[i]
                predictions.append(dict(candidate=SELECTED, C=float(C),
                    source_row_1based=int(row.source_row_1based), expID=int(row.expID),
                    pair_track=row.pair_track, fold=fold, observed=int(y[i]),
                    p_acoustic=float(probability), scope=TUNING_SCOPE))
        if not np.isfinite(oof).all():
            raise RuntimeError("Incomplete full-training tuning predictions")
        summaries.append(dict(candidate=SELECTED, candidate_order=0, C=float(C),
            inner_brier=float(np.mean((oof-y)**2)), inner_log_loss=f.binary_log_loss(y, oof),
            n_inner_scored=len(y), n_inner_groups=int(frame.expID.nunique()), scope=TUNING_SCOPE))
    summary = pd.DataFrame(summaries)
    best = f.choose(summary, (SELECTED,))
    summary["selected"] = summary.C.eq(float(best.C))
    return dict(C=float(best.C), tuning=summary, fold_scores=pd.DataFrame(fold_scores),
                oof=pd.DataFrame(predictions), preprocessing=preprocessing)


def check_prediction_frame(frame):
    needed = {"CallType", "Context", "Distance", "Npenguins", "VocalNcallsBefore"}
    if not isinstance(frame, pd.DataFrame) or not needed.issubset(frame) or not len(frame):
        raise ValueError("Supply nonempty rows with the five prediction covariates")
    result = frame.copy()
    if result[list(needed)].isna().any().any():
        raise ValueError("Prediction covariates must be observed")
    if not set(result.CallType).issubset({"control", *f.CALLS}) or not set(result.Context).issubset(f.CONTEXTS):
        raise ValueError("Unknown prediction call type or context")
    inferred_type = np.where(result.CallType.eq("control"), "control", "call")
    if "Type" in result:
        if result.Type.isna().any() or not np.array_equal(result.Type.to_numpy(), inferred_type):
            raise ValueError("Stimulus Type and CallType disagree")
    else:
        result["Type"] = inferred_type
    for field in ("Distance", "Npenguins", "VocalNcallsBefore"):
        result[field] = pd.to_numeric(result[field], errors="raise").astype(float)
        if not np.isfinite(result[field]).all():
            raise ValueError(f"Nonfinite prediction covariate: {field}")
    if not result.Distance.between(4, 256).all():
        raise ValueError("Branch prediction is restricted to the 4-256 m propagation support")
    if (result.Npenguins <= 0).any() or (result.VocalNcallsBefore < 0).any():
        raise ValueError("Positive group size and nonnegative baseline calls required")
    return result


def model_artifact(details, C, curves, frame, policy_hash):
    return dict(version="q2-acoustic-approach-final-v1", selected_method=SELECTED,
        target=TARGET, C=float(C), **details,
        frozen_M7=dict(sha256=f.sha(curves), model_id="M7", curve_count=9,
            parameter_count=27, support_m=[4, 256]),
        policy_sha256=policy_hash, training_rows=len(frame), training_events=int(frame.observed.sum()),
        fit_scope="full_training_fit_not_out_of_sample_evaluation",
        C_selection_scope=TUNING_SCOPE, acoustic_input_domain_m=[4, 256],
        behavior_training_global_distance_m=[float(frame.Distance.min()), float(frame.Distance.max())],
        behavior_support_note="Valid M7 inputs do not imply joint behavioral observation support; downstream Q3 must retain call-type, context and group-size support flags.",
        raw_control_acoustic_input=0., predictive_gain_proven=False,
        Q3_joint_replaced=False, Q4_radius_updated=False)


def predict(frame, artifact, curves):
    """Replay the model, checking its acoustic input domain, not statistical support.

    Legal M7 distances do not establish behavioral joint support for the call
    type, context, group size and baseline specified by a prediction row.
    """
    if not isinstance(artifact, dict):
        artifact = json.loads(Path(artifact).read_text(encoding="utf-8"))
    if artifact.get("selected_method") != SELECTED or artifact.get("target") != TARGET:
        raise ValueError("This predictor accepts only the selected acoustic approach artifact")
    if artifact.get("feature_names") != list(s.feature_names(SELECTED)) or artifact.get("C") not in f.CS:
        raise ValueError("Final-model feature or C contract mismatch")
    frozen = artifact.get("frozen_M7", {})
    if frozen.get("sha256") != f.sha(curves) or frozen.get("model_id") != "M7" or frozen.get("support_m") != [4, 256]:
        raise ValueError("Frozen M7 identity or support mismatch")
    frame = check_prediction_frame(frame)
    cues = f.FrozenM7(curves).evaluate(frame)
    matrix = s.design(frame, cues, SELECTED)
    mean, scale, coefficient = (np.asarray(artifact[name], float) for name in
        ("scaler_mean", "scaler_scale", "model_coefficients"))
    expected = (matrix.shape[1],)
    if any(value.shape != expected or not np.isfinite(value).all() for value in (mean, scale, coefficient)) or np.any(scale <= 0):
        raise ValueError("Invalid final-model scaler or coefficients")
    intercept = float(artifact["intercept"])
    if not np.isfinite(intercept):
        raise ValueError("Invalid final-model intercept")
    probability = expit(((matrix-mean)/scale) @ coefficient + intercept)
    if not np.isfinite(probability).all():
        raise RuntimeError("Nonfinite selected-model prediction")
    return probability


def run(policy_path=POLICY, out=DEFAULT_OUT):
    out = Path(out).resolve()
    if not out.is_relative_to(DEFAULT_OUT.resolve()):
        raise ValueError("Mainline outputs must remain within results/q2/acoustic_mainline")
    selection = load_selection(policy_path)
    locks = selection["locks"]
    data, curves = selection["inputs"]["behavior_inputs"], selection["inputs"]["frozen_curve_parameters"]
    frame = a.read_inputs(data)
    cues = f.FrozenM7(curves).evaluate(frame)
    out.mkdir(parents=True, exist_ok=True)
    exported = export_selected(selection, out)
    tuned = select_C(frame, cues)
    for name, table in (("full_training_tuning", tuned["tuning"]),
                        ("full_training_fold_scores", tuned["fold_scores"]),
                        ("full_training_oof", tuned["oof"])):
        table.to_csv(out/(name+".csv"), index=False, float_format="%.12g", lineterminator="\n")
    (out/"full_training_preprocessing.json").write_text(json.dumps(tuned["preprocessing"], indent=2, allow_nan=False),
                                                         encoding="utf-8", newline="\n")
    probability, details = s.fit_predict(frame, frame, frame.observed.to_numpy(int), cues, cues, SELECTED, tuned["C"])
    artifact = model_artifact(details, tuned["C"], curves, frame, f.sha(policy_path))
    np.testing.assert_allclose(predict(frame, artifact, curves), probability, rtol=0, atol=1e-13)
    (out/"final_model.json").write_text(json.dumps(artifact, ensure_ascii=False, indent=2, allow_nan=False),
                                        encoding="utf-8", newline="\n")
    training = frame[["source_row_1based", "expID", "Type", "CallType", "Context", "Distance",
                      "Npenguins", "VocalNcallsBefore", "observed"]].copy()
    training["p_acoustic"], training["prediction_scope"] = probability, "full_training_in_sample"
    training.to_csv(out/"training_predictions.csv", index=False, float_format="%.12g", lineterminator="\n")
    policy = selection["policy"]
    adopted = dict(selected_method=SELECTED, target=TARGET, target_events=23,
        branch=policy["branch"], selection_scope=policy["selection_scope"],
        decision_basis=policy["decision_basis"], decision_date=policy["decision_date"],
        predictive_gain_proven=policy["predictive_gain_proven"],
        precision_maintenance_status=policy["precision_maintenance_status"],
        validated_run_manifest_sha256=policy["validated_run_manifest_sha256"],
        validation_decision_sha256=policy["validation_decision_sha256"],
        policy_sha256=f.sha(policy_path), exported_validation=exported,
        final_C=tuned["C"], final_C_selection_metric="all_stimulus_Brier",
        final_fit_scope="full_training_fit_not_new_external_validation",
        fitted_methods=[SELECTED], full_training_tuning_model_fits=15, final_model_fits=1,
        main_updated=False, Q3_joint_replaced=False, Q4_radius_updated=False)
    (out/"selection.json").write_text(json.dumps(adopted, ensure_ascii=False, indent=2, allow_nan=False),
                                      encoding="utf-8", newline="\n")
    if any(f.sha(path) != digest for path, digest in locks.items()):
        raise RuntimeError("Approved evidence changed during branch mainline publication")
    names = ["selected_oof.csv", "selected_scores.csv", "selected_calibration.csv",
        "full_training_tuning.csv", "full_training_fold_scores.csv", "full_training_oof.csv",
        "full_training_preprocessing.json", "final_model.json", "training_predictions.csv", "selection.json"]
    code = [Path(__file__), Path(a.__file__), Path(s.__file__), Path(f.__file__),
            ROOT/"q2/fusion_models.py", ROOT/"q2/models.py"]
    manifest = dict(version="q2-acoustic-approach-mainline-run-v1", selected_method=SELECTED, target=TARGET,
        policy_sha256=f.sha(policy_path), rows=278, events=23, final_C=tuned["C"],
        evidence_hashes={path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.as_posix(): digest
                         for path, digest in locks.items()},
        code_hashes={path.relative_to(ROOT).as_posix(): f.sha(path) for path in code},
        output_sha256={name: f.sha(out/name) for name in names},
        python=platform.python_version(), packages=dict(numpy=np.__version__, pandas=pd.__version__,
            scipy=scipy.__version__, scikit_learn=sklearn.__version__),
        original_evidence_unchanged=True, nested_OOF_recomputed=False,
        full_training_tuning_folds=5, C_values=list(f.CS), fitted_methods=[SELECTED],
        full_training_tuning_model_fits=15, final_model_fits=1,
        train_probability_replay_tolerance=1e-13,
        predictive_gain_proven=False, precision_maintenance_status=policy["precision_maintenance_status"],
        main_updated=False, Q3_joint_replaced=False, Q4_radius_updated=False,
        scope="explicitly selected research-branch binary approach model; saved validation export plus full-training deployment fit")
    (out/"manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False),
                                      encoding="utf-8", newline="\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, default=POLICY)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    result = run(args.policy, args.out)
    print(json.dumps(dict(output=str(args.out), selected_method=result["selected_method"],
                          final_C=result["final_C"], nested_OOF_recomputed=False)))


if __name__ == "__main__":
    main()
