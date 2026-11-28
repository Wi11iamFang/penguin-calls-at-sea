"""Run the fixed A=0 composition comparison and replay its downstream interface."""
from argparse import ArgumentParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from q2.research import decision_audit
from .acoustic_adaptation import digest, publish_file, save_metadata, validate_boundaries
from .conditional_rebuild import approach_masses, conditional_composition, rebuild


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/q3"
DEFAULT_OUT = RESULTS / "conditional_followup"
VERSION = "q3-conditional-followup-v1"
MODEL_VERSION = "q3-conditional-rebuild-deploy-v1"
OLD_MODEL = RESULTS / "joint_model.json"
DONOR_MODEL = RESULTS / "acoustic_adaptation/joint_model.json"
M7 = ROOT / "results/q2/fusion/fitted_parameters.json"
P_COLUMNS = [f"p_{i:03b}" for i in range(8)]
KEYS = ["Context", "CallType", "Distance", "Npenguins", "VocalNcallsBefore"]


def metadata(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_verified_events():
    archive = RESULTS / "conditional_rebuild"
    manifest = metadata(archive / "run_manifest.json")
    if manifest.get("version") != "q3-conditional-rebuild-v1":
        raise ValueError("The verified conditional rebuild is required.")
    for relative, expected in manifest["input_sha256"].items():
        actual = (ROOT / relative).resolve()
        if not actual.is_relative_to(ROOT) or digest(actual) != expected:
            raise ValueError(f"Original fold input differs from the registered archive: {relative}")
    if digest(archive / "eight_state_oof.csv") != manifest["output_sha256"]["eight_state_oof.csv"]:
        raise ValueError("Archived conditional-rebuild predictions were changed.")
    donor = metadata(DONOR_MODEL.parent / "run_manifest.json")
    legacy = metadata(ROOT / "results/q2/structure_decision/decision/manifest.json")
    if (digest(DONOR_MODEL) != donor["output_sha256"]["joint_model.json"]
            or digest(OLD_MODEL) != legacy["input_hashes"]["frozen_q3"]
            or digest(M7) != donor["frozen_m7_sha256"]
            or manifest["data_sha256"] != donor["input_sha256"]):
        raise ValueError("Model or M7 identity differs from the verified inputs.")
    d = pd.read_csv(RESULTS / "derived_events.csv")
    if (len(d), d.expID.nunique(), d.pair_track.nunique(),
            d.h.sum(), d.v_any.sum(), d.a_flag.sum()) != (278, 139, 28, 68, 85, 23):
        raise ValueError("Unexpected Data02 endpoint counts.")
    if not np.array_equal(d.state_main, 4*d.h + 2*d.v_any + d.a_flag):
        raise ValueError("Unexpected Q3 state definition.")
    return d, manifest["data_sha256"]


def check_forecasts(model, out):
    table = pd.read_csv(out / "q4_conditional_probabilities.csv")
    legacy = pd.read_csv(RESULTS / "q4_conditional_probabilities.csv").set_index(KEYS, verify_integrity=True)
    donor = pd.read_csv(DONOR_MODEL.parent / "q4_conditional_probabilities.csv").set_index(KEYS, verify_integrity=True)
    indexed = table.set_index(KEYS, verify_integrity=True)
    current = indexed.reindex(legacy.index)
    if len(current) != 480 or not indexed.index.equals(legacy.index):
        raise ValueError("Q4 export keys or order differ from the original scenarios.")
    fields = ["stratum_n", "distance_min", "distance_max", "group_min", "group_max",
              "distance_extrapolation", "group_extrapolation", "distance_cell_n", "exact_condition_n",
              "distance_cell_any", "exact_condition_any", "support_label", "vocal_definition",
              "approach_definition", *[f"observed_{c:03b}" for c in range(8)]]
    pd.testing.assert_frame_equal(current[fields], legacy[fields], check_dtype=False, check_exact=True)
    natural = table.CallType.ne("control").to_numpy()
    old_p = legacy[P_COLUMNS].to_numpy(float)
    donor_p = donor.reindex(legacy.index)[P_COLUMNS].to_numpy(float)
    p = current[P_COLUMNS].to_numpy(float)
    base = rebuild(old_p, donor_p, natural)
    np.testing.assert_allclose(p[~natural], old_p[~natural], atol=1e-14, rtol=0)
    np.testing.assert_allclose(approach_masses(p), approach_masses(base), atol=1e-12, rtol=0)
    np.testing.assert_allclose(conditional_composition(p)[:, :, 1],
                               conditional_composition(old_p)[:, :, 1], atol=1e-12, rtol=0)
    result = decision_audit.replay_export(model, table)
    result.update(approach_margin_preserved=True, approach_group_composition_preserved=True,
                  observation_support_unchanged=True)
    return result


def check_oof(out):
    old = pd.read_csv(RESULTS / "conditional_rebuild/eight_state_oof.csv")
    old = old.loc[old.method.eq("acoustic_rebuild")]
    new = pd.read_csv(out / "joint_oof.csv")
    identity = ["validation", "csv_line"]
    fields = ["fold", "expID", "pair_track", "CallType", "Context", "state"]
    a = old.rename(columns={"state_main": "state"}).set_index(identity, verify_integrity=True).sort_index()
    b = new.set_index(identity, verify_integrity=True).sort_index()
    pd.testing.assert_frame_equal(a[fields], b[fields], check_dtype=False, check_exact=True)
    pa, pb = a[P_COLUMNS].to_numpy(float), b[P_COLUMNS].to_numpy(float)
    natural = a.CallType.ne("control").to_numpy()
    np.testing.assert_allclose(approach_masses(pb), approach_masses(pa), atol=2e-12, rtol=0)
    np.testing.assert_allclose(pb[~natural], pa[~natural], atol=2e-12, rtol=0)
    np.testing.assert_allclose(pb[:, 1::2], pa[:, 1::2], atol=2e-12, rtol=0)
    return {"selected_held_out_rows": len(b), "folds_and_protected_probabilities_match": True}


def check_recruitment(out):
    """The acoustic A margin is identical for the natural-call Q4 scenarios."""
    result = pd.read_csv(out / "boundary/decision_ranges.csv")
    prior = pd.read_csv(DONOR_MODEL.parent / "boundary/decision_ranges.csv")
    keys = ["CallType", "Context", "candidate", "tau", "q"]
    columns = ["behavior_status", "joint_status", "behavior_radius_m", "joint_radius_m", "limiter"]
    a, b = (t.loc[t.goal.eq("recruitment")].set_index(keys).sort_index()[columns]
            for t in (result, prior))
    pd.testing.assert_frame_equal(a, b, check_dtype=False, atol=1e-7, rtol=0)
    return {"matching_recruitment_scenarios": len(a)}


def old_result_hashes():
    return {file.relative_to(ROOT).as_posix(): digest(file)
            for question in ("q2", "q3") for file in (ROOT / "results" / question).rglob("*")
            if file.is_file() and not file.is_relative_to(DEFAULT_OUT)}


def output_directory(path):
    out = Path(path).resolve()
    protected = ROOT / "results"
    if out != DEFAULT_OUT and (out.is_relative_to(protected) or protected.is_relative_to(out)):
        raise ValueError("Use the conditional follow-up directory or a separate output directory.")
    if out.exists() and any(out.iterdir()):
        manifest = out / "run_manifest.json"
        if not manifest.is_file() or metadata(manifest).get("version") != VERSION:
            raise ValueError("The output directory already contains unrelated files.")
    return out


def normalize_text_outputs(stage):
    for f in stage.rglob("*"):
        if f.is_file() and f.suffix in {".csv", ".json", ".svg", ".md"}:
            original = f.read_bytes()
            canonical = original.replace(b"\r\n", b"\n")
            if canonical != original:
                f.write_bytes(canonical)


def run(out=DEFAULT_OUT):
    from .conditional_followup_fit import fit_and_score
    from .conditional_boundary import audit, load_model
    from .conditional_followup_outputs import export

    out = output_directory(out)
    previous = old_result_hashes()
    d, input_sha = read_verified_events()
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".build-", dir=out) as tmp:
        stage = Path(tmp)
        oof, shift, fitting = fit_and_score(d, stage)
        oof.to_csv(stage / "joint_oof.csv", index=False, float_format="%.17g", lineterminator="\n")
        oof = pd.read_csv(stage / "joint_oof.csv")
        record = {
            "version": MODEL_VERSION,
            "old_model_sha256": digest(OLD_MODEL),
            "donor_model_sha256": digest(DONOR_MODEL),
            "frozen_m7_sha256": digest(M7),
            "no_approach_log_odds_shift": float(shift),
            "selected_variant": fitting["selected_variant"],
            "endpoint_approach": "ApproachYesNo == 1",
            "endpoint_vocal": "VocalNcalls > 0",
            "input_sha256": input_sha,
        }
        save_metadata(stage / "joint_model.json", record)
        model = load_model(stage / "joint_model.json")
        timing = export(d, model, oof, stage)
        forecasts = check_forecasts(model, stage) | check_oof(stage)
        scenarios = pd.read_csv(stage / "q4_conditional_probabilities.csv")
        audit(model, d, scenarios, stage / "boundary")
        boundary = validate_boundaries(model, stage) | check_recruitment(stage)
        if previous != old_result_hashes():
            raise RuntimeError("A prior Q2 or Q3 result was changed.")
        normalize_text_outputs(stage)
        manifest = {
            "version": VERSION, "source_revision_reference": "06f357bc1e81508535a07340fb3ed07aa41f2bc8",
            "input_sha256": input_sha, "fitting": fitting,
            "forecasts": forecasts, "timing": timing, "boundary": boundary,
            "previous_result_files_verified": len(previous),
            "code_sha256": {name: digest(ROOT / name) for name in (
                "q3/CONDITIONAL_FOLLOWUP_PROTOCOL.md", "q3/conditional_followup.py",
                "q3/conditional_followup_fit.py", "q3/conditional_followup_outputs.py",
                "q3/conditional_followup_figure.py", "q3/conditional_boundary.py",
                "q2/research/decision_audit.py")},
            "output_sha256": {file.relative_to(stage).as_posix(): digest(file)
                              for file in sorted(stage.rglob("*")) if file.is_file()},
        }
        save_metadata(stage / "run_manifest.json", manifest)
        for file in sorted(stage.rglob("*")):
            if file.is_file() and file.name != "run_manifest.json":
                publish_file(file, out / file.relative_to(stage), stage.name)
        publish_file(stage / "run_manifest.json", out / "run_manifest.json", stage.name)
    print(json.dumps({"selected": fitting["selected_variant"], "forecasts": forecasts,
                      "timing": timing, "boundary": boundary}, ensure_ascii=False))
    return manifest


def verify(out=DEFAULT_OUT):
    from .conditional_boundary import load_model
    from .conditional_followup_outputs import validate

    out = Path(out).resolve()
    manifest = metadata(out / "run_manifest.json")
    if manifest["version"] != VERSION:
        raise ValueError("Unexpected follow-up result version.")
    for name, expected in manifest["output_sha256"].items():
        path = (out / name).resolve()
        if not path.is_relative_to(out) or digest(path) != expected:
            raise ValueError(f"Follow-up output differs from its manifest: {name}")
    for name, expected in manifest["code_sha256"].items():
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or digest(path) != expected:
            raise ValueError(f"Follow-up code differs from its manifest: {name}")
    d, input_sha = read_verified_events()
    record = metadata(out / "joint_model.json")
    if input_sha != record["input_sha256"]:
        raise ValueError("Data02 identity differs from the follow-up model.")
    model = load_model(out / "joint_model.json")
    check_forecasts(model, out)
    check_oof(out)
    validate(d, model, pd.read_csv(out / "joint_oof.csv"), out)
    result = validate_boundaries(model, out) | check_recruitment(out)
    print(json.dumps(result, ensure_ascii=False))
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--verify", action="store_true", help="Check the saved model and outputs.")
    args = parser.parse_args()
    (verify if args.verify else run)(args.out)


if __name__ == "__main__":
    main()
