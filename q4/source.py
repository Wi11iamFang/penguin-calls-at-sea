"""Identity of the selected Q3 gate model consumed by Q4."""
import json
from pathlib import Path

from q3.conditional_boundary import CURVES, DONOR_MODEL, OLD_MODEL
from q3.conditional_gate_deploy import BASELINE_MODEL, VERSION as MODEL_VERSION
from q3.conditional_rebuild import sha
from q3.source_provenance import verify_sources


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/q3/conditional_gate_trial"
DEFAULT_ARTIFACT = SOURCE / "joint_model.json"


def source_identity():
    """Check the selected gate artifacts and recursively frozen model inputs."""
    model = json.loads(DEFAULT_ARTIFACT.read_text(encoding="utf-8"))
    decision = json.loads((SOURCE / "gate_selection.json").read_text(encoding="utf-8"))
    manifest = json.loads((SOURCE / "run_manifest.json").read_text(encoding="utf-8"))
    baseline = json.loads(BASELINE_MODEL.read_text(encoding="utf-8"))
    if (model.get("version") != MODEL_VERSION or model.get("selected_variant") != "context_gate"
            or decision.get("accepted") is not True
            or decision.get("selected_variant") != "context_gate"
            or decision.get("selected_beta") != model.get("beta")
            or decision.get("searching_center") != model.get("searching_center")
            or manifest.get("comparison") != decision
            or model.get("input_sha256") != manifest.get("input_sha256")):
        raise ValueError("Q4 requires the accepted, internally consistent Q3 context gate.")
    expected = {
        BASELINE_MODEL: model["baseline_model_sha256"],
        OLD_MODEL: baseline["old_model_sha256"],
        DONOR_MODEL: baseline["donor_model_sha256"],
        CURVES: baseline["frozen_m7_sha256"],
    }
    for name in ("joint_model.json", "q4_conditional_probabilities.csv", "joint_oof.csv",
                 "gate_selection.json"):
        expected[SOURCE / name] = manifest["output_sha256"][name]
    archive_path = SOURCE / "run_manifest.json"
    verify_sources(ROOT, archive_path, manifest["code_sha256"])
    registry_path = ROOT / "q3/source_migrations.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    certified = registry["archives"].get(sha(archive_path), {}).get("certified_paths", [])
    code_files = set(manifest["code_sha256"]) | set(certified)
    for relative in code_files:
        path = (ROOT / relative).resolve()
        if not path.is_relative_to(ROOT):
            raise ValueError("Q3 source manifest contains a path outside the repository.")
        expected[path] = sha(path)
    expected[archive_path] = sha(archive_path)
    expected[registry_path] = sha(registry_path)
    for path, digest in expected.items():
        if sha(path) != digest:
            raise ValueError(f"Selected Q3 dependency differs from its stored identity: {path.name}")
    return {
        "model_version": MODEL_VERSION,
        "selected_variant": model["selected_variant"],
        "input_sha256": model["input_sha256"],
        "beta": model["beta"],
        "searching_center": model["searching_center"],
        "no_approach_log_odds_shift": baseline["no_approach_log_odds_shift"],
        "dependency_sha256": {path.relative_to(ROOT).as_posix(): sha(path) for path in expected},
        "source_verification": "Q3 archived source locks with certified equivalent mainline replacements",
        "certified_migration_paths": certified,
    }
