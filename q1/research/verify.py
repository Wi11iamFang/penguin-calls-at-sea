"""Independent checks of complete held-out rows, probability semantics and score arithmetic."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from q1.data import CLASSES, load_data


def verify(data, out):
    predictions = pd.read_csv(out / "predictions.csv")
    scores = pd.read_csv(out / "scores.csv")
    audits = pd.read_csv(out / "fitting_audit.csv")
    source = data.set_index("row_id")
    source_dates = pd.to_datetime(source.Date, format="%d/%m/%Y").dt.strftime("%Y-%m-%d")
    audit_checks = 0
    for record in audits.itertuples():
        train = json.loads(record.train_row_ids)
        test = json.loads(record.test_row_ids)
        assert not set(train) & set(test)
        assert not set(source_dates.loc[train]) & set(source_dates.loc[test])
        assert len(train) == record.n_train and len(test) == record.n_test
        expected_train = set(source.index[source_dates.str.startswith("2021-")]) if record.validation == "year_forward" else set(source.index[source_dates != record.held])
        expected_test = set(source.index) - expected_train
        if record.stage == "outer_fit":
            assert set(train) == expected_train and set(test) == expected_test
        else:
            assert set(train) | set(test) == expected_train
            assert not (set(train) | set(test)) & expected_test
        prior = source.loc[train, "CallType"].value_counts().reindex(CLASSES).to_numpy() / len(train)
        np.testing.assert_allclose(prior, [record.train_prior_flat, record.train_prior_mod, record.train_prior_tv], atol=1e-11)
        if record.model == "B_common_flags_values":
            medians = source.loc[train, ["F02", "PulseRate"]].median().to_numpy()
            np.testing.assert_allclose(medians, [record.median_F02, record.median_PulseRate], atol=1e-9)
        audit_checks += 1
    columns = ["p_" + c for c in CLASSES]
    assert not predictions.duplicated(["validation", "model", "rule", "row_id"]).any()
    assert set(predictions.model) == {"A_common", "A_order", "A_detuning", "A_harmonic", "A_full",
                                     "A_additive", "B_flags", "B_common_flags", "B_common_flags_values"}
    year = pd.to_datetime(data.Date, format="%d/%m/%Y").dt.year
    checks = []
    for (validation, model, rule), block in predictions.groupby(["validation", "model", "rule"]):
        expected = set(data.row_id if validation == "date_holdout" else data.loc[year == 2022, "row_id"])
        assert set(block.row_id) == expected
        assert list(block.actual) == list(source.loc[block.row_id, "CallType"])
        probability = block[columns].to_numpy()
        assert np.isfinite(probability).all() and (probability >= 0).all() and (probability <= 1).all()
        np.testing.assert_allclose(probability.sum(axis=1), 1, atol=1e-9)
        y = pd.Categorical(block.actual, categories=CLASSES).codes
        pred = pd.Categorical(block.predicted, categories=CLASSES).codes
        assert (pred >= 0).all()
        if rule == "ordinary":
            np.testing.assert_array_equal(pred, probability.argmax(axis=1))
        elif rule == "balanced":
            for held, rows in block.groupby("held"):
                train = source.index[source_dates.str.startswith("2021-")] if validation == "year_forward" else source.index[source_dates != held]
                prior = source.loc[train, "CallType"].value_counts().reindex(CLASSES).to_numpy() / len(train)
                np.testing.assert_allclose(rows[["train_prior_" + c for c in CLASSES]], np.tile(prior, (len(rows), 1)), atol=1e-11)
                decision = (rows[columns].to_numpy() / prior).argmax(axis=1)
                np.testing.assert_array_equal(decision, pd.Categorical(rows.predicted, categories=CLASSES).codes)
        else:
            raise AssertionError(f"Unknown decision rule: {rule}")
        counts = np.zeros((3, 3), dtype=int)
        np.add.at(counts, (y, pred), 1)
        hits = np.diag(counts)
        recalls = hits / counts.sum(axis=1)
        f1 = np.divide(2 * hits, counts.sum(axis=0) + counts.sum(axis=1),
                       out=np.zeros(3), where=(counts.sum(axis=0) + counts.sum(axis=1)) > 0)
        values = {"accuracy": hits.sum() / len(block), "balanced_accuracy": recalls.mean(),
                  "macro_f1": f1.mean(), "log_loss": -np.log(probability[np.arange(len(y)), y]).mean(),
                  "brier": np.square(probability - np.eye(3)[y]).sum(axis=1).mean(),
                  "tv_recall": recalls[2]}
        reference = scores[(scores.validation == validation) & (scores.model == model) & (scores.rule == rule)]
        assert len(reference) == 1
        for metric, value in values.items():
            np.testing.assert_allclose(value, reference.iloc[0][metric], atol=1e-9, rtol=1e-9)
        checks.append({"validation": validation, "model": model, "rule": rule,
                       "n": len(block), "metrics_recomputed": list(values)})
    # The decision rule may change a label, but never the underlying probability vector.
    for (_, _), block in predictions.groupby(["validation", "model"]):
        ordinary = block[block.rule == "ordinary"].sort_values("row_id")
        balanced = block[block.rule == "balanced"].sort_values("row_id")
        assert len(ordinary) == len(balanced)
        np.testing.assert_allclose(ordinary[columns], balanced[columns], atol=0, rtol=0)
    pairs = pd.read_csv(out / "beat_pairs.csv")
    assert len(pairs) == 24 and pairs.PulseRate.notna().sum() == 20
    assert set(pairs.row_id) == set(data.loc[data.CallType == "tv", "row_id"])
    assert pairs.PulseRate.isna().sum() == 4
    np.testing.assert_allclose(pairs.delta_f, abs(source.loc[pairs.row_id, "F02"].to_numpy()
                                                - source.loc[pairs.row_id, "F01"].to_numpy()))
    readiness = json.loads((out / "audio_readiness.json").read_text(encoding="utf-8"))
    assert readiness["accuracy"] is None and readiness["classifier_or_llm_listening_run"] is False
    result = {"passed": True, "prediction_groups": len(checks), "checks": checks,
              "probability_rule_separation": True, "all_expected_test_rows": True,
              "no_beat_imputation": True, "no_audio_accuracy_claim": True,
              "training_boundary_records_checked": audit_checks,
              "training_only_medians_and_priors": True,
              "scope": "Output identities, arithmetic and saved fit boundaries; pipeline construction is also code-reviewed."}
    (out / "verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("results/q1/research"))
    args = p.parse_args()
    result = verify(load_data(args.data), args.out)
    print(f"Verified {result['prediction_groups']} held-out prediction groups.")


if __name__ == "__main__":
    main()
