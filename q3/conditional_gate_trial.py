"""Run the single final Q3 gate comparison on the existing Data02 archive."""
from argparse import ArgumentParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .acoustic_adaptation import digest, publish_file, save_metadata
from .conditional_followup import P_COLUMNS, read_verified_events, normalize_text_outputs
from .source_provenance import verify_sources


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/q3"
BASE = RESULTS / "conditional_followup"
DEFAULT_OUT = RESULTS / "conditional_gate_trial"
VERSION = "q3-conditional-gate-trial-v1"
MODEL_VERSION = "q3-hunting-gate-model-v1"


def metadata(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_input():
    manifest = metadata(BASE / "run_manifest.json")
    if (manifest.get("version"), manifest["fitting"]["selected_variant"]) != ("q3-conditional-followup-v1", "a0_tilt"):
        raise ValueError("The previously selected 110-adjusted model is required.")
    for name in ("joint_oof.csv", "joint_model.json"):
        if digest(BASE / name) != manifest["output_sha256"][name]:
            raise ValueError(f"The archived model input changed: {name}")
    d, sha = read_verified_events()
    if sha != manifest["input_sha256"]:
        raise ValueError("Data02 differs from the baseline follow-up run.")
    return d, sha


def check_identity(out):
    keys = ["validation", "csv_line"]
    ids = ["fold", "expID", "pair_track", "CallType", "Context", "state"]
    old = pd.read_csv(BASE / "joint_oof.csv").set_index(keys, verify_integrity=True).sort_index()
    candidate = pd.read_csv(out / "gate_candidate_oof.csv").set_index(keys, verify_integrity=True).sort_index()
    chosen = pd.read_csv(out / "joint_oof.csv").set_index(keys, verify_integrity=True).sort_index()
    for frame in (candidate, chosen):
        pd.testing.assert_frame_equal(old[ids], frame[ids], check_dtype=False, check_exact=True)
    p, q = (frame[P_COLUMNS].to_numpy(float) for frame in (old, candidate))
    if not np.isfinite(q).all() or not (q > 0).all():
        raise ValueError("Candidate has invalid cell masses.")
    natural = old.CallType.ne("control").to_numpy()
    np.testing.assert_allclose(q.sum(axis=1), 1, rtol=0, atol=2e-12)
    np.testing.assert_allclose(q[~natural], p[~natural], rtol=0, atol=2e-12)
    np.testing.assert_allclose(q[:, 1::2], p[:, 1::2], rtol=0, atol=2e-12)
    pv, qv = p[:, [2, 4, 6]], q[:, [2, 4, 6]]
    np.testing.assert_allclose(qv / qv.sum(axis=1, keepdims=True), pv / pv.sum(axis=1, keepdims=True),
                               rtol=0, atol=2e-12)
    accepted = metadata(out / "gate_selection.json")["accepted"]
    np.testing.assert_allclose(chosen[P_COLUMNS].to_numpy(float), q if accepted else p,
                               rtol=0, atol=2e-12)
    y = old.state.to_numpy(int)
    scored = natural & (y % 2 == 0)
    active = y[scored] != 0
    before = pv[scored].sum(axis=1) / p[scored, ::2].sum(axis=1)
    after = qv[scored].sum(axis=1) / q[scored, ::2].sum(axis=1)
    expected = np.zeros(len(y))
    expected[scored] = (np.log(np.where(active, before, 1-before)) -
                        np.log(np.where(active, after, 1-after)))
    ix = np.arange(len(y))
    joint_delta = np.log(p[ix, y]) - np.log(q[ix, y])
    np.testing.assert_allclose(joint_delta, expected, rtol=0, atol=2e-12)
    return {"oof_rows": len(old), "a1_sea_wave_and_active_composition_preserved": True,
            "selected_predictions_match_decision": True,
            "joint_loss_change_equals_the_action_gate_change": True}


def protected_outputs():
    return {p.relative_to(ROOT).as_posix(): digest(p)
            for q in ("q2", "q3") for p in (ROOT / "results" / q).rglob("*")
            if p.is_file() and not p.is_relative_to(DEFAULT_OUT)}


def destination(path):
    out = Path(path).resolve()
    protected = ROOT / "results"
    if out != DEFAULT_OUT and (out.is_relative_to(protected) or protected.is_relative_to(out)):
        raise ValueError("Use the conditional gate output or a separate trial directory.")
    if out.exists() and any(out.iterdir()):
        manifest = out / "run_manifest.json"
        if not manifest.is_file() or metadata(manifest).get("version") != VERSION:
            raise ValueError("The output directory already contains unrelated files.")
    return out


def run(out=DEFAULT_OUT):
    from .conditional_gate_fit import fit_and_score

    out = destination(out)
    previous = protected_outputs()
    d, input_sha = check_input()
    scratch = ROOT / "scratch"
    scratch.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="q3-gate-build-", dir=scratch) as tmp:
        stage = Path(tmp)
        oof, summary = fit_and_score(d, stage)
        oof.to_csv(stage / "joint_oof.csv", index=False, float_format="%.17g", lineterminator="\n")
        oof = pd.read_csv(stage / "joint_oof.csv")
        checks = check_identity(stage)
        downstream = None
        code_paths = ["q3/CONDITIONAL_GATE_PROTOCOL.md", "q3/conditional_gate_trial.py",
                      "q3/conditional_gate_fit.py", "q3/conditional_followup_fit.py", "q3/source_provenance.py"]
        if summary["accepted"]:
            from .conditional_gate_deploy import export, load_model

            record = {
                "version": MODEL_VERSION, "baseline_model_sha256": digest(BASE / "joint_model.json"),
                "beta": float(summary["beta"]), "searching_center": float(summary["searching_center"]),
                "input_sha256": input_sha, "selected_variant": summary["selected_variant"],
            }
            save_metadata(stage / "joint_model.json", record)
            model = load_model(stage / "joint_model.json")
            downstream = export(d, model, oof, stage)
            code_paths.extend(["q3/conditional_gate_deploy.py", "q3/conditional_boundary.py",
                               "q3/acoustic_boundary.py", "q2/research/decision_audit.py"])
        if previous != protected_outputs():
            raise RuntimeError("A previous Q2 or Q3 result was changed.")
        normalize_text_outputs(stage)
        manifest = {
            "version": VERSION, "source_revision_reference": "f6b14e39913481afc1d40559996364b566e5b791",
            "input_sha256": input_sha,
            "baseline_oof_sha256": digest(BASE / "joint_oof.csv"),
            "comparison": summary, "checks": checks, "downstream": downstream,
            "previous_result_files_verified": len(previous),
            "code_sha256": {path: digest(ROOT / path) for path in code_paths},
            "output_sha256": {f.relative_to(stage).as_posix(): digest(f)
                              for f in sorted(stage.rglob("*")) if f.is_file()},
        }
        save_metadata(stage / "run_manifest.json", manifest)
        for f in sorted(stage.rglob("*")):
            if f.is_file() and f.name != "run_manifest.json":
                publish_file(f, out / f.relative_to(stage), stage.name)
        publish_file(stage / "run_manifest.json", out / "run_manifest.json", stage.name)
    print(json.dumps({"comparison": summary, "checks": checks, "downstream": downstream}, ensure_ascii=False))
    return manifest


def verify(out=DEFAULT_OUT):
    out = Path(out).resolve()
    manifest = metadata(out / "run_manifest.json")
    if manifest["version"] != VERSION:
        raise ValueError("Unexpected gate result version.")
    verify_sources(ROOT, out / "run_manifest.json", manifest["code_sha256"])
    for name, expected in manifest["output_sha256"].items():
        path = (out / name).resolve()
        if not path.is_relative_to(out) or digest(path) != expected:
            raise ValueError(f"Gate output differs from its manifest: {name}")
    d, input_sha = check_input()
    if manifest["input_sha256"] != input_sha or manifest["baseline_oof_sha256"] != digest(BASE/"joint_oof.csv"):
        raise ValueError("The gate trial was built from different input predictions.")
    checks = check_identity(out)
    if manifest["comparison"]["accepted"]:
        from .conditional_gate_deploy import load_model, validate

        checks.update(validate(d, load_model(out / "joint_model.json"), pd.read_csv(out/"joint_oof.csv"), out))
    print(json.dumps(checks, ensure_ascii=False))
    return checks


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--verify", action="store_true", help="Check saved forecasts without refitting.")
    args = parser.parse_args()
    (verify if args.verify else run)(args.out)


if __name__ == "__main__":
    main()
