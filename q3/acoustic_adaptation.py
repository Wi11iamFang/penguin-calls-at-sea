"""Adapt the adopted frozen acoustic structure to the Q3 joint model."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from q2.research import approach_mainline, decision_audit
from q2.research.functional import FrozenM7
from .audit import load_data, paths
from .joint import STATES, folds

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "results/q3/acoustic_adaptation"
VERSION = "q3-acoustic-adaptation-v1"
BASE_MAIN = "700f579aa27b61f7a9eab9bddb388292f86d856c"
KEYS = ["Context", "CallType", "Distance", "Npenguins", "VocalNcallsBefore"]
STATES_COLUMNS = [f"p_{i:03b}" for i in range(8)]
MARGINALS = {
    "p_heads": STATES[:, 0], "p_vocal": STATES[:, 1], "p_approach": STATES[:, 2],
    "p_any": np.arange(8) != 0,
}
SUPPORT_COLUMNS = [
    "stratum_n", "distance_min", "distance_max", "group_min", "group_max",
    "distance_extrapolation", "group_extrapolation", "distance_cell_n", "exact_condition_n",
    "distance_cell_any", "exact_condition_any", "support_label",
    *[f"observed_{i:03b}" for i in range(8)],
]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_metadata(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_metadata(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def check_sources(selection):
    source, _ = paths(ROOT)
    if not source.is_file():
        raise FileNotFoundError("Supply --data or Q3_DATA02 with the original Data02 CSV.")
    provenance = read_metadata(selection["inputs"]["source_manifest"])
    if digest(source) != provenance["source_sha256"]:
        raise ValueError("Data02 SHA-256 differs from the selected Q2 evidence.")
    d = load_data(ROOT)
    prior = pd.read_csv(selection["inputs"]["behavior_inputs"])
    ids = d.csv_line.to_numpy() - 1
    if not np.array_equal(ids, prior.source_row_1based):
        raise ValueError("Frozen Q2 rows must map to Q3 csv_line minus one.")
    shared = [c for c in prior if c != "source_row_1based"]
    pd.testing.assert_frame_equal(d[shared].reset_index(drop=True), prior[shared],
                                  check_dtype=False, check_exact=True)
    counts = {
        "rows": len(d), "pairs": d.expID.nunique(), "natural_tracks": d.pair_track.nunique(),
        "heads": d.h.sum(), "vocal_any": d.v_any.sum(), "vocal_net_increase": d.v_original.sum(),
        "approach_flag": d.a_flag.sum(), "approach_time_available": d.a_time.sum(),
        "control_approach": d.loc[d.CallType.eq("control"), "a_flag"].sum(),
    }
    counts = {k: int(v) for k, v in counts.items()}
    if list(counts.values()) != [278, 139, 28, 68, 85, 81, 23, 28, 0]:
        raise ValueError(f"Unexpected event definitions or input counts: {counts}")
    if not np.array_equal(d.state_main, 4*d.HeadsUpYesNo.eq(1) +
                          2*d.VocalNcalls.gt(0) + d.ApproachYesNo.eq(1)):
        raise ValueError("Q3 eight states do not follow the approved event flags.")
    return d, counts, provenance["source_sha256"]


def check_simplex(frame):
    p = frame[STATES_COLUMNS].to_numpy(float)
    if (not np.isfinite(p).all() or (p < 0).any()
            or not np.allclose(p.sum(axis=1), 1, rtol=0, atol=2e-12)):
        raise ValueError("Invalid normalized eight-state distribution.")
    for name, mask in MARGINALS.items():
        if not np.allclose(frame[name], p @ mask, rtol=0, atol=2e-12):
            raise ValueError(f"{name} does not equal the relevant eight-state sum.")
    return p


def validate_occurrence(d, out):
    full = pd.read_csv(out / "q4_conditional_probabilities.csv")
    rep = pd.read_csv(out / "joint_representative.csv")
    check_simplex(full)
    check_simplex(rep)
    for table, name, length in ((full, "q4_conditional_probabilities", 480),
                                (rep, "joint_representative", 36)):
        old = pd.read_csv(ROOT / f"results/q3/{name}.csv")
        if len(table) != length or table.duplicated(KEYS).any():
            raise ValueError(f"Unexpected grid size or duplicate key: {name}")
        fields = KEYS + SUPPORT_COLUMNS + ["vocal_definition", "approach_definition"]
        pd.testing.assert_frame_equal(table[fields].sort_values(KEYS).reset_index(drop=True),
                                      old[fields].sort_values(KEYS).reset_index(drop=True),
                                      check_dtype=False, check_exact=True)
    subset = full.loc[full.Distance.isin([50, 100, 150])]
    fields = KEYS + STATES_COLUMNS + list(MARGINALS)
    pd.testing.assert_frame_equal(rep[fields].sort_values(KEYS).reset_index(drop=True),
                                  subset[fields].sort_values(KEYS).reset_index(drop=True),
                                  check_dtype=False, check_exact=False, atol=2e-12, rtol=0)

    oof = pd.read_csv(out / "joint_oof.csv")
    check_simplex(oof)
    methods = {"legacy", "compact", "free", "acoustic", "quadratic"}
    if set(oof.model) != methods or set(oof.validation) != {"pair", "track"}:
        raise ValueError("Missing fixed models or grouped evaluation schemes.")
    reference = d[["csv_line", "expID", "pair_track", "CallType", "Context", "state_main"]].rename(
        columns={"state_main": "state"}).sort_values("csv_line").reset_index(drop=True)
    for label, group in (("pair", "expID"), ("track", "pair_track")):
        archive = pd.read_csv(ROOT / f"results/q3/joint_{label}_folds.csv")
        archived_folds = archive.set_index("row_id").fold.reindex(d.row_id).to_numpy()
        expected = np.full(len(d), -1)
        for fold, (train, test) in enumerate(folds(d, group)):
            if set(d.iloc[train][group]) & set(d.iloc[test][group]):
                raise ValueError(f"Group overlap in the {label} validation.")
            expected[test] = fold
        if not np.array_equal(expected, archived_folds):
            raise ValueError(f"{label} folds differ from the archived Q3 comparison.")
        for method in methods:
            saved = oof.loc[oof.validation.eq(label) & oof.model.eq(method)].sort_values(
                "csv_line").reset_index(drop=True)
            pd.testing.assert_frame_equal(saved[reference.columns], reference, check_dtype=False)
            if not np.array_equal(saved.fold, expected):
                raise ValueError(f"Incorrect held-out assignments for {label}/{method}.")
    return {"q4_rows": len(full), "representative_rows": len(rep), "oof_rows": len(oof),
            "states_and_marginals_verified": True, "support_matches_legacy": True,
            "out_of_fold_membership_matches_legacy": True}


def archived_procedure_comparison(out, oof):
    """Contrast the historical Q3 procedure with the new selected occurrence model."""
    result = []
    for scheme in ("pair", "track"):
        archive = pd.read_csv(ROOT / f"results/q3/joint_oof_{scheme}_bernoulli.csv")
        new = oof.loc[oof.validation.eq(scheme) & oof.model.eq("acoustic")]
        identity = ["csv_line", "expID", "CallType", "Context", "state"]
        archive, new = (frame.sort_values("csv_line").reset_index(drop=True) for frame in (archive, new))
        pd.testing.assert_frame_equal(archive[identity], new[identity], check_dtype=False)
        for subset, mask in (("all", np.ones(len(new), bool)), ("natural", new.CallType.ne("control"))):
            for method, frame in (("archived_q3_joint_loss_tuning", archive), ("acoustic_approach_brier_tuning", new)):
                block = frame.loc[mask]
                probs, states = block[STATES_COLUMNS].to_numpy(), block.state.to_numpy(int)
                y, p = STATES[states], probs @ STATES
                row = {"validation": scheme, "comparison_scope": "same_held_out_rows_different_tuning",
                       "subset": subset, "procedure": method, "n": len(block),
                       "joint_log_loss": float(-np.log(np.clip(probs[np.arange(len(states)), states],
                                                               1e-15, 1)).mean())}
                for j, endpoint in enumerate(("heads", "vocal", "approach")):
                    clipped = np.clip(p[:, j], 1e-15, 1 - 1e-15)
                    row[endpoint + "_brier"] = float(np.mean((y[:, j] - p[:, j])**2))
                    row[endpoint + "_log_loss"] = float(-np.mean(y[:, j] * np.log(clipped) +
                                                                 (1 - y[:, j]) * np.log1p(-clipped)))
                result.append(row)
    pd.DataFrame(result).to_csv(out / "archived_q3_comparison.csv", index=False,
                                float_format="%.16g", lineterminator="\n")


def validate_boundaries(model, out):
    table = pd.read_csv(out / "boundary/decision_ranges.csv")
    count = 0
    fields = ["CallType", "Context", "goal", "q", "support_min_m", "support_max_m"]
    for key, group in table.groupby(fields, dropna=False):
        status = group.behavior_status.unique()
        serialized = group.behavior_pass_intervals.unique()
        if len(status) != 1 or len(serialized) != 1:
            raise ValueError("A behavioral pass set changed with the acoustic decision rule.")
        intervals = json.loads(serialized[0])
        if status[0] == "unsupported":
            if intervals or group.behavior_radius_m.notna().any():
                raise ValueError("Unsupported scenarios must have an empty pass set.")
            continue
        call, context, goal, cutoff, lo, hi = key
        points = [lo, hi, *[v for a, b in intervals for v in (a, (a + b)/2, b)]]
        frame = pd.DataFrame(dict(CallType=call, Context=context, Distance=points,
                                  Npenguins=8, VocalNcallsBefore=0))
        marginal = model.predict(frame) @ STATES[:, decision_audit.GOALS[goal]]
        tolerance = 1e-8
        for (start, end), probs in zip(intervals, marginal[2:].reshape(-1, 3)):
            if not (lo - tolerance <= start <= end <= hi + tolerance) or (probs < cutoff - tolerance).any():
                raise ValueError("An exported behavioral pass interval disagrees with the joint model.")
            if any(abs(point - lo) > tolerance and abs(point - hi) > tolerance
                   and abs(probability - cutoff) > tolerance
                   for point, probability in zip((start, end), probs[[0, 2]])):
                raise ValueError("An interior behavioral boundary does not meet its threshold.")
        if status[0] == "below_near":
            if group.behavior_radius_m.notna().any() or marginal[0] > cutoff + tolerance:
                raise ValueError("Inconsistent near-end failure.")
        else:
            if not intervals or abs(intervals[0][0] - lo) > tolerance:
                raise ValueError("The first reported range is disconnected from the near end.")
            radius = intervals[0][1]
            expected_status = "right_censored" if abs(radius - hi) <= decision_audit.DISTANCE_TOL else "crossing"
            if status[0] != expected_status or not np.allclose(group.behavior_radius_m, radius,
                                                               atol=tolerance, rtol=0):
                raise ValueError("The behavioral range is not the first connected component.")
        count += 1
    return {"supported_scenarios_checked": count, "exported_endpoints_and_midpoints_verified": True}


def protected_outputs():
    saved = {}
    for question in ("q2", "q3"):
        for path in (ROOT / "results" / question).rglob("*"):
            if path.is_file() and not path.is_relative_to(DEFAULT_OUT):
                saved[path.relative_to(ROOT).as_posix()] = digest(path)
    return saved


def output_directory(path):
    out = Path(path).resolve()
    if out != DEFAULT_OUT and any(
        out.is_relative_to(location) or location.is_relative_to(out)
        for location in (ROOT / "results/q2", ROOT / "results/q3")
    ):
        raise ValueError("Use the acoustic adaptation output directory or a separate directory.")
    if out.exists() and any(out.iterdir()):
        manifest = out / "run_manifest.json"
        if not manifest.is_file() or read_metadata(manifest).get("version") != VERSION:
            raise ValueError("The output directory already contains unrelated files.")
    return out


def publish_file(source, target, build_name):
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{build_name}.tmp")
    # Create the publication file beside the destination so it inherits that
    # directory's permissions, including on Windows when the build is private.
    with temporary.open("xb") as stream:
        try:
            stream.write(source.read_bytes())
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def run(out=DEFAULT_OUT):
    from .acoustic_joint import fit_and_compare
    from .acoustic_outputs import export

    out = output_directory(out)
    before = protected_outputs()
    selection = approach_mainline.load_selection(root=ROOT)
    d, counts, input_sha = check_sources(selection)
    curves = selection["inputs"]["frozen_curve_parameters"]
    frozen = FrozenM7(curves)
    binary_path = ROOT / "results/q2/acoustic_mainline/final_model.json"
    binary_reference = read_metadata(binary_path)
    if (binary_reference["frozen_M7"]["sha256"] != frozen.source_hash
            or binary_reference["target"] != "ApproachYesNo == 1"
            or binary_reference["training_events"] != 23):
        raise ValueError("The adopted binary handoff and the frozen M7 curves disagree.")

    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".build-", dir=out) as temporary:
        stage = Path(temporary)
        model = fit_and_compare(d, frozen, stage)
        record = model.to_record()
        record["input_sha256"] = input_sha
        record["event_counts"] = counts
        save_metadata(stage / "joint_model.json", record)
        oof = pd.read_csv(stage / "joint_oof.csv")
        downstream = export(d, model, oof, stage)
        checks = validate_occurrence(d, stage)
        archived_procedure_comparison(stage, oof)
        bounds = decision_audit.run(selection["inputs"]["behavior_inputs"], curves,
                                    stage / "joint_model.json",
                                    stage / "q4_conditional_probabilities.csv", stage / "boundary")
        boundary_checks = validate_boundaries(model, stage)
        if before != protected_outputs():
            raise RuntimeError("A previous Q2 or Q3 result was changed.")
        manifest = {
            "version": VERSION, "base_main": BASE_MAIN, "selected": "acoustic",
            "selection_scope": "research_branch_structural_preference",
            "input_sha256": input_sha, "frozen_m7_sha256": frozen.source_hash,
            "q2_binary_model_sha256": digest(binary_path),
            "historical_binary_evidence": {
                "mode": "independent_binary_approach",
                "clear_gain_status": selection["decision"]["clear_gain_status"],
                "precision_maintenance_status": selection["decision"]["precision_maintenance_status"],
                "decision_sha256": selection["policy"]["validation_decision_sha256"],
            },
            "counts": counts, "validation": checks, "downstream_validation": downstream,
            "continuous_boundary_replay": bounds["q3_export_replay"],
            "continuous_boundary_verification": boundary_checks,
            "protected_old_result_file_count": len(before),
            "protected_old_results_unchanged": True,
            "code_sha256": {name: digest(ROOT / name) for name in (
                "q3/ACOUSTIC_PROTOCOL.md", "q3/acoustic_adaptation.py", "q3/acoustic_joint.py",
                "q3/acoustic_outputs.py", "q3/acoustic_figures.py", "q2/research/decision_audit.py")},
            "output_sha256": {file.relative_to(stage).as_posix(): digest(file)
                              for file in sorted(stage.rglob("*")) if file.is_file()},
        }
        save_metadata(stage / "run_manifest.json", manifest)
        for file in sorted(stage.rglob("*")):
            if file.is_file() and file.name != "run_manifest.json":
                publish_file(file, out / file.relative_to(stage), stage.name)
        publish_file(stage / "run_manifest.json", out / "run_manifest.json", stage.name)
    print(json.dumps({"selected": "acoustic", "events": counts, "validation": checks}, ensure_ascii=False),
          flush=True)
    return manifest


def verify(out=DEFAULT_OUT):
    from .acoustic_joint import AcousticJoint
    from .acoustic_outputs import validate_exports

    out = Path(out)
    manifest = read_metadata(out / "run_manifest.json")
    if manifest["version"] != VERSION:
        raise ValueError("Unexpected acoustic adaptation output version.")
    for name, expected in manifest["output_sha256"].items():
        path = (out / name).resolve()
        if not path.is_relative_to(out.resolve()) or digest(path) != expected:
            raise ValueError(f"Result hash differs from the run manifest: {name}")
    for name, expected in manifest["code_sha256"].items():
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or digest(path) != expected:
            raise ValueError(f"Validation code differs from the run manifest: {name}")
    selection = approach_mainline.load_selection(root=ROOT)
    d, _, input_sha = check_sources(selection)
    frozen = FrozenM7(selection["inputs"]["frozen_curve_parameters"])
    record = read_metadata(out / "joint_model.json")
    if input_sha != record["input_sha256"]:
        raise ValueError("The model was fitted to a different Data02 file.")
    model = AcousticJoint.from_record(record, frozen)
    joint = pd.read_csv(out / "q4_conditional_probabilities.csv")
    decision_audit.replay_export(model, joint)
    checks = validate_occurrence(d, out)
    validate_exports(d, model, out)
    checks.update(validate_boundaries(model, out))
    print(json.dumps(checks, ensure_ascii=False), flush=True)
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Original Data02 CSV, or set Q3_DATA02.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--verify", action="store_true", help="Replay saved results without fitting.")
    args = parser.parse_args()
    if args.data is not None:
        os.environ["Q3_DATA02"] = str(args.data.resolve())
    (verify if args.verify else run)(args.out)


if __name__ == "__main__":
    main()
