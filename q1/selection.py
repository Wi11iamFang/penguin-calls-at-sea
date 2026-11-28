"""Read the declared paper mainline without mixing candidate models or decisions."""
import argparse
import json
from pathlib import Path

import pandas as pd

from .research.artifacts import resolve_bundle, validate_manifest, sha256, MANIFEST


def mainline():
    choice = json.loads(Path(__file__).with_name("mainline.json").read_text(encoding="utf-8"))
    expected = {"schema_version": 1, "model": "A_full", "decision_rule": "balanced",
                "feature_dimension": 12, "classifier": "ExtraTreesClassifier", "trees": 128,
                "min_samples_leaf": 5, "max_features": 1.0, "random_state": 20261126}
    if any(choice.get(key) != value for key, value in expected.items()):
        raise ValueError("Unsupported mainline declaration; revise and validate the study protocol before changing it.")
    return choice


def selected_results(out):
    choice = mainline()
    bundle = resolve_bundle(Path(out))
    manifest = validate_manifest(bundle)
    certificate = json.loads((bundle / "verification.json").read_text(encoding="utf-8"))
    if certificate.get("passed") is not True or certificate.get("run_id") != manifest["run_id"] or certificate.get("manifest_sha256") != sha256(bundle / MANIFEST):
        raise ValueError("The current mainline run has no valid bound verification certificate.")
    scores = pd.read_csv(bundle / "scores.csv")
    chosen = scores[(scores.model == choice["model"]) & (scores.rule == choice["decision_rule"])]
    if len(chosen) != 2 or set(chosen.validation) != {"date_holdout", "year_forward"} or not chosen.task.eq("A").all():
        raise ValueError("The sealed bundle does not contain the declared two-scenario task-A mainline.")
    return {"model": choice["model"], "decision_rule": choice["decision_rule"],
            "run_id": manifest["run_id"], "bundle": str(bundle),
            "scores": chosen.to_dict("records"), "declaration": choice}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/q1/research"))
    result = selected_results(parser.parse_args(argv).out)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
