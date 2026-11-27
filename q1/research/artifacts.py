"""Immutable research runs, complete manifests and atomic publication pointers.

Legacy flat results remain readable as historical artifacts but cannot receive a
new PASS. A fresh run is generated beneath ``out/runs`` and becomes current only
after its complete payload and semantic verification succeed.
"""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import uuid

SCHEMA_VERSION = 2
MANIFEST = "run_manifest.json"
VERIFICATION = "verification.json"
POINTER = "CURRENT.json"
TEXT_SUFFIXES = {".csv", ".json", ".md", ".svg", ".txt"}
REQUIRED_NUMERIC = frozenset({
    "additive_coefficients.csv", "additive_knots.csv", "additive_tuning.csv",
    "audio_readiness.json", "beat_leave_one_date.csv", "beat_oof.csv", "beat_pairs.csv",
    "beat_summary.json", "beat_within_date.csv", "calibration.csv", "comparisons.csv",
    "cue_summary.json", "cue_tests.csv", "cues.csv", "feature_summary.csv",
    "fitting_audit.csv", "folds.csv", "harmonic_orders.csv", "models_summary.json",
    "predictions.csv", "scores.csv", "within_date_pairwise.csv", "within_date_pairwise_by_day.csv",
})
FIGURE_STEMS = ("cue_plane", "beat_consistency", "common_measurement_scores", "recorded_protocol_scores")
REQUIRED_FIGURES = frozenset({f"figures/{stem}{suffix}" for stem in FIGURE_STEMS
                            for suffix in (".pdf", ".svg", ".png", ".source.csv", ".alignment.json")}
                           | {"figures/captions.md", "figures/manifest.json"})


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _read(path):
    try:
        result = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Missing or invalid research artifact: {path}") from exc
    if not isinstance(result, dict):
        raise ValueError(f"Expected an object in {path}")
    return result


def required_outputs(plots_requested):
    return REQUIRED_NUMERIC | (REQUIRED_FIGURES if plots_requested else frozenset())


def _payload_files(bundle):
    files = {}
    for path in Path(bundle).rglob("*"):
        if path.is_symlink():
            raise ValueError(f"Symlinks are not permitted inside a sealed run: {path}")
        if path.is_file():
            relative = path.relative_to(bundle).as_posix()
            if relative not in {MANIFEST, VERIFICATION}:
                files[relative] = path
    return files


def canonicalize_payload(bundle):
    """Use LF text before hashing; Git's text normalization must not break seals."""
    for path in _payload_files(Path(bundle)).values():
        if path.suffix.lower() in TEXT_SUFFIXES:
            original = path.read_bytes()
            canonical = original.replace(b"\r\n", b"\n")
            if original != canonical:
                path.write_bytes(canonical)


def begin_run(container, metadata):
    container = Path(container).resolve()
    if container.is_symlink() or (container / MANIFEST).exists() and not (container / "runs").exists() and _read(container / MANIFEST).get("schema_version") == 2:
        raise ValueError("--out must name a result container, not a sealed run.")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex
    bundle = container / "runs" / run_id
    bundle.mkdir(parents=True, exist_ok=False)
    manifest = {**metadata, "schema_version": SCHEMA_VERSION, "run_id": run_id,
                "status": "running", "created_at": now(), "outputs": {},
                "text_encoding": "UTF-8 with LF newlines; hashes cover published bytes"}
    atomic_json(bundle / MANIFEST, manifest)
    return bundle


def seal_run(bundle):
    bundle = Path(bundle).resolve()
    manifest = _read(bundle / MANIFEST)
    if manifest.get("status") != "running":
        raise ValueError("Only a running bundle can be sealed.")
    canonicalize_payload(bundle)
    files = _payload_files(bundle)
    expected = required_outputs(manifest.get("plots_requested") is True)
    if set(files) != expected:
        raise ValueError(f"Payload mismatch: missing={sorted(expected-set(files))}, extra={sorted(set(files)-expected)}")
    manifest.update(status="validating", sealed_at=now(), outputs={
        name: {"sha256": sha256(path), "bytes": path.stat().st_size} for name, path in sorted(files.items())})
    atomic_json(bundle / MANIFEST, manifest)
    return manifest


def resolve_bundle(out):
    out = Path(out).resolve()
    if (out / POINTER).is_file():
        pointer = _read(out / POINTER)
        if pointer.get("schema_version") != 1:
            raise ValueError("Unsupported CURRENT pointer schema.")
        run_id = pointer.get("run_id", "")
        relative = pointer.get("path", "")
        if not re.fullmatch(r"[0-9]{8}T[0-9]{6}Z-[0-9a-f]{32}", run_id) or relative != f"runs/{run_id}":
            raise ValueError("Invalid CURRENT run identity/path; no fallback to old results.")
        bundle = (out / relative).resolve()
        if not bundle.is_relative_to(out) or bundle.name != run_id:
            raise ValueError("CURRENT escapes the result container.")
        if not (bundle / MANIFEST).is_file() or sha256(bundle / MANIFEST) != pointer.get("manifest_sha256"):
            raise ValueError("CURRENT manifest digest does not match its completed run.")
        return bundle
    if (out / MANIFEST).is_file():
        return out
    raise ValueError(f"No current or sealed run at {out}. Run python -m q1.research first.")


def validate_manifest(bundle, *, allowed_statuses=("completed",)):
    bundle = Path(bundle).resolve()
    manifest = _read(bundle / MANIFEST)
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Legacy unsealed results cannot receive a new PASS; regenerate with python -m q1.research.")
    if manifest.get("status") not in allowed_statuses:
        raise ValueError(f"Run is not in a verifiable state: {manifest.get('status')}")
    run_id = manifest.get("run_id", "")
    if not re.fullmatch(r"[0-9]{8}T[0-9]{6}Z-[0-9a-f]{32}", run_id) or bundle.name != run_id:
        raise ValueError("Manifest run identity does not match its directory.")
    if type(manifest.get("plots_requested")) is not bool:
        raise ValueError("Manifest must declare whether figures were requested.")
    for key in ("input_sha256", "expected_input_sha256", "protocol_sha256"):
        if not re.fullmatch(r"[0-9a-f]{64}", str(manifest.get(key, ""))):
            raise ValueError(f"Missing provenance digest: {key}")
    sources = manifest.get("source_code_sha256")
    if not isinstance(sources, dict) or not sources or any(not re.fullmatch(r"[0-9a-f]{64}", str(v)) for v in sources.values()):
        raise ValueError("Missing source-code provenance.")
    files = _payload_files(bundle)
    declared = manifest.get("outputs")
    expected = required_outputs(manifest["plots_requested"])
    if not isinstance(declared, dict) or set(declared) != expected or set(files) != expected:
        raise ValueError("Run payload is incomplete or contains undeclared/mixed-run files.")
    for name, entry in declared.items():
        relative = PurePosixPath(name)
        if relative.is_absolute() or ".." in relative.parts or "\\" in name:
            raise ValueError("Unsafe payload path.")
        path = files[name]
        if not isinstance(entry, dict) or path.stat().st_size != entry.get("bytes") or sha256(path) != entry.get("sha256"):
            raise ValueError(f"Payload hash mismatch: {name}")
    return manifest


def write_verification(bundle, result):
    bundle = Path(bundle).resolve()
    manifest = _read(bundle / MANIFEST)
    if manifest.get("status") != "completed" or result.get("run_id") != manifest.get("run_id") or result.get("passed") is not True:
        raise ValueError("Cannot certify an uncompleted or mismatched run.")
    certificate = {**result, "manifest_sha256": sha256(bundle / MANIFEST)}
    atomic_json(bundle / VERIFICATION, certificate)


def invalidate_verification(bundle, error):
    bundle = Path(bundle).resolve()
    if not bundle.is_dir():
        return
    try:
        run_id = _read(bundle / MANIFEST).get("run_id")
    except ValueError:
        run_id = None
    atomic_json(bundle / VERIFICATION, {"passed": False, "run_id": run_id, "status": "invalid",
                                       "error": str(error), "checked_at": now()})


def complete_run(container, bundle, result):
    container, bundle = Path(container).resolve(), Path(bundle).resolve()
    manifest = validate_manifest(bundle, allowed_statuses=("validating",))
    if bundle.parent != container / "runs":
        raise ValueError("Cannot publish a run from another container.")
    if result.get("passed") is not True or result.get("run_id") != manifest["run_id"] or result.get("prediction_groups") != 36 or result.get("training_boundary_records_checked") != 357:
        raise ValueError("Semantic verification did not complete for this exact run.")
    manifest.update(status="completed", completed_at=now())
    atomic_json(bundle / MANIFEST, manifest)
    write_verification(bundle, result)
    # This single-file replace is the commit point; all prior runs remain intact.
    atomic_json(container / POINTER, {"schema_version": 1, "run_id": manifest["run_id"],
                                     "path": f"runs/{manifest['run_id']}",
                                     "manifest_sha256": sha256(bundle / MANIFEST)})
    return bundle


def mark_failed(bundle, error):
    bundle = Path(bundle).resolve()
    manifest = _read(bundle / MANIFEST)
    # A successfully committed run must never be retroactively marked failed.
    if manifest.get("status") == "completed":
        return
    manifest.update(status="failed", failed_at=now(), error=f"{type(error).__name__}: {error}")
    atomic_json(bundle / MANIFEST, manifest)
    invalidate_verification(bundle, error)
