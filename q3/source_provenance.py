"""Verify the original source locks or a recorded, output-equivalent mainline replay."""
from hashlib import sha256
import json
from pathlib import Path


def verify_sources(root, manifest_path, code_sha256):
    """Only an exact archived manifest can use its individually certified replacements."""
    registry = json.loads(Path(__file__).with_name("source_migrations.json").read_text(encoding="utf-8"))
    archive_digest = sha256(manifest_path.read_bytes()).hexdigest()
    expected = dict(code_sha256)
    if archive_digest in registry["archives"]:
        for name in registry["archives"][archive_digest]["certified_paths"]:
            expected[name] = registry["replayed_source_sha256"][name]
    for name, expected_hash in expected.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or sha256(path.read_bytes()).hexdigest() != expected_hash:
            raise ValueError(f"Source differs from its verified run: {name}")
