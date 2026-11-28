"""Rebuild the archived Q3 response probabilities with fixed conditional composition.

The script only reads committed held-out predictions. It performs no fit or tuning.
"""
from argparse import ArgumentParser
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .joint import STATES


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/q3"
DEFAULT_OUT = RESULTS / "conditional_rebuild"
VERSION = "q3-conditional-rebuild-v1"
P = [f"p_{c:03b}" for c in range(8)]
BEHAVIORS = ("heads", "vocal", "approach")
SCHEMES = {"pair": "expID", "track": "pair_track"}
NAMES = ("joint_nll", "approach_brier", "approach_nll", "heads_brier",
         "heads_nll", "vocal_brier", "vocal_nll")
DRAWS = 5000
SEED = 20261130


def read_by_line(path, events):
    frame = pd.read_csv(path).set_index("csv_line", verify_integrity=True)
    if set(frame.index) != set(events.index):
        raise ValueError(f"Different held-out records in {path}.")
    frame = frame.loc[events.index]
    cols = ["expID", "CallType", "Context"]
    pd.testing.assert_frame_equal(frame[cols], events[cols], check_dtype=False)
    np.testing.assert_array_equal(frame.state, events.state_main)
    return frame


def check_probabilities(p):
    assert (p > 0).all() and np.isfinite(p).all()
    np.testing.assert_allclose(p.sum(axis=1), 1, atol=2e-12, rtol=0)


def approach_masses(p):
    # Columns of the 4 H/V by 2 A table are A=0 and A=1.
    return p.reshape(-1, 4, 2).sum(axis=1)


def conditional_composition(p):
    return p.reshape(-1, 4, 2) / approach_masses(p)[:, None, :]


def rebuild(old, donor, natural):
    p = old.copy()
    p[natural] = (conditional_composition(old[natural]) *
                  approach_masses(donor[natural])[:, None, :]).reshape(-1, 8)
    return p


def losses(p, state):
    y = STATES[state]
    marg = p @ STATES
    result = {"joint_nll": -np.log(p[np.arange(len(p)), state])}
    for j, name in enumerate(BEHAVIORS):
        q = marg[:, j]
        result[name + "_brier"] = (q-y[:,j])**2
        result[name + "_nll"] = -np.log(np.where(y[:,j], q, 1-q))
    return pd.DataFrame(result)[list(NAMES)]


def grouped_differences(diff, group, scheme, subset, name, ref):
    blocks = diff.groupby(group, sort=True, observed=True)
    counts = blocks.size()
    totals = blocks.sum().loc[counts.index]
    block_counts = counts.to_numpy()
    block_losses = totals.to_numpy()
    n = block_counts.sum()
    weights = np.random.default_rng(SEED).multinomial(
        len(counts), np.repeat(1/len(counts), len(counts)), DRAWS)
    draws = (weights @ block_losses) / (weights @ block_counts)[:, None]
    lo, hi = np.quantile(draws, [.025, .975], axis=0)
    leave_one = (block_losses.sum(axis=0) - block_losses) / (n-block_counts)[:, None]
    return [dict(validation=scheme, subset=subset, method=name, reference=ref,
                 n_trials=int(n), n_clusters=len(counts), metric=metric,
                 delta=float(diff[metric].mean()), low=float(lo[j]), high=float(hi[j]),
                 leave_one_min=float(leave_one[:,j].min()),
                 leave_one_max=float(leave_one[:,j].max()))
            for j, metric in enumerate(diff.columns)]


def check_rebuild(old, donor, p, natural, y):
    check_probabilities(p)
    assert np.array_equal(p[~natural], old[~natural])
    q = approach_masses(p[natural])
    donor_marg = approach_masses(donor[natural])
    p_old_comp = conditional_composition(old)
    comp = conditional_composition(p)
    np.testing.assert_allclose(q, donor_marg, rtol=0, atol=2e-14)
    np.testing.assert_allclose(comp, p_old_comp, rtol=0, atol=2e-14)
    diff = losses(p, y) - losses(old, y)
    np.testing.assert_allclose(diff.joint_nll, diff.approach_nll, rtol=0, atol=3e-15)
    return {"max_approach_marginal_error": float(np.abs(q-donor_marg).max()),
            "max_conditional_composition_error": float(np.abs(comp-p_old_comp).max()),
            "max_loss_identity_error": float(np.abs(diff.joint_nll-diff.approach_nll).max()),
            "control_eight_cells_identical": True}


def load_predictions(scheme, events, new):
    path = RESULTS / f"joint_oof_{scheme}_bernoulli.csv"
    old = read_by_line(path, events)
    original_folds = pd.read_csv(RESULTS / f"joint_{scheme}_folds.csv").set_index(
        "row_id", verify_integrity=True).loc[events.row_id]
    np.testing.assert_array_equal(original_folds.expID, events.expID)
    folds = original_folds.fold.to_numpy()
    sub = new.loc[new.validation.eq(scheme)]
    donors = {name: read_by_line_frame(sub.loc[sub.model.eq(name)], events)
              for name in ("acoustic", "compact")}
    for donor in donors.values():
        np.testing.assert_array_equal(donor.fold, folds)
        np.testing.assert_array_equal(donor.pair_track, events.pair_track)
    np.testing.assert_array_equal(donors["acoustic"].lambda_value, donors["compact"].lambda_value)
    for frame in (old, *donors.values()):
        check_probabilities(frame[P].to_numpy())
    return old[P].to_numpy(), {key: dt[P].to_numpy() for key, dt in donors.items()}, folds


def read_by_line_frame(frame, events):
    dt = frame.set_index("csv_line", verify_integrity=True)
    assert set(dt.index) == set(events.index)
    dt = dt.loc[events.index]
    cols = ["expID", "CallType", "Context", "Distance", "Npenguins", "VocalNcallsBefore"]
    pd.testing.assert_frame_equal(dt[cols], events[cols], check_dtype=False)
    np.testing.assert_array_equal(dt.state, events.state_main)
    return dt


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def input_hashes():
    files = [
        "derived_events.csv", "acoustic_adaptation/joint_oof.csv",
        "acoustic_adaptation/run_manifest.json",
        *(f"joint_{scheme}_folds.csv" for scheme in SCHEMES),
        *(f"joint_oof_{scheme}_bernoulli.csv" for scheme in SCHEMES),
    ]
    return {f"results/q3/{name}": sha(RESULTS / name) for name in files}


def output_directory(path):
    out = Path(path).resolve()
    protected = ROOT / "results"
    if out != DEFAULT_OUT and (out.is_relative_to(protected) or protected.is_relative_to(out)):
        raise ValueError("Use the conditional-rebuild result directory or a separate output directory.")
    if out.exists() and any(out.iterdir()):
        marker = out / "run_manifest.json"
        if not marker.is_file() or json.loads(marker.read_text(encoding="utf-8")).get("version") != VERSION:
            raise ValueError("The target already contains unrelated results.")
    return out


def run(out=DEFAULT_OUT):
    out = output_directory(out)
    locked = input_hashes()
    events = pd.read_csv(RESULTS/"derived_events.csv").set_index("csv_line", verify_integrity=True)
    assert (len(events), events.expID.nunique(), events.pair_track.nunique(),
            events.a_flag.sum(), events.v_any.sum()) == (278,139,28,23,85)
    y = events.state_main.to_numpy(int)
    np.testing.assert_array_equal(y, 4*events.h + 2*events.v_any + events.a_flag)
    natural = events.CallType.ne("control").to_numpy()
    assert (int(natural.sum()), int(events.loc[~natural, "a_flag"].sum())) == (139,0)
    donor_file = RESULTS/"acoustic_adaptation/joint_oof.csv"
    new = pd.read_csv(donor_file)
    before = json.loads((RESULTS/"acoustic_adaptation/run_manifest.json").read_text(encoding="utf-8"))
    if sha(donor_file) != before["output_sha256"]["joint_oof.csv"]:
        raise ValueError("The donor fold predictions differ from the acoustic-run manifest.")

    scores, differences, rows, sample, checks = [], [], [], [], {}
    for scheme, group in SCHEMES.items():
        old, donors, folds = load_predictions(scheme, events, new)
        reconstructed = {"old": old, **{f"{nm}_rebuild": rebuild(old, donor, natural)
                                       for nm, donor in donors.items()}}
        np.testing.assert_allclose(rebuild(old, old, natural), old, rtol=0, atol=2e-15)
        checks[scheme] = {name: check_rebuild(old, donor, reconstructed[f"{name}_rebuild"], natural, y)
                          for name, donor in donors.items()}
        estimates = {label: losses(p, y) for label,p in reconstructed.items()}
        anchors = events.reset_index()[["csv_line","expID","pair_track","CallType","Context","Distance",
                                        "Npenguins","VocalNcallsBefore","h","v_any","a_flag","state_main"]]
        anchors.insert(0, "validation", scheme)
        anchors["fold"] = folds
        for label, p in reconstructed.items():
            row = anchors.assign(method=label)
            row[P] = p
            row[["p_heads","p_vocal","p_approach"]] = p @ STATES
            rows.append(row)
            for key, take in (("all",np.ones(len(events),bool)), ("natural",natural)):
                marginal = approach_masses(p)[take,1]
                event = y[take]%2
                scores.append(dict(validation=scheme, subset=key, method=label,
                                   n_trials=int(take.sum()), approach_events=int(event.sum()),
                                   **estimates[label].loc[take].mean().to_dict(),
                                   approach_mean=marginal.mean(), approach_observed=event.mean(),
                                   approach_ap=average_precision_score(event,marginal),
                                   approach_auc=roc_auc_score(event,marginal)))
        for key, take in (("all",np.ones(len(events),bool)), ("natural",natural)):
            for label, ref in (("acoustic_rebuild","old"), ("compact_rebuild","old"),
                               ("acoustic_rebuild","compact_rebuild")):
                diff = estimates[label].loc[take] - estimates[ref].loc[take]
                differences.extend(grouped_differences(diff, events[group].to_numpy()[take],
                                                       scheme, key, label, ref))
            # Both predictions use the same natural A margin. Scope stays natural,
            # so this difference isolates the behavior composition, not the controls.
            if key == "natural":
                diff = estimates["acoustic_rebuild"].loc[take] - losses(donors["acoustic"], y).loc[take]
                differences.extend(grouped_differences(diff, events[group].to_numpy()[take],
                                                       scheme, key, "acoustic_rebuild", "archived_joint_acoustic"))
        true111 = y == 7
        assert true111.sum() == 14
        for label, p in (("old",old), ("archived_joint_acoustic",donors["acoustic"]),
                         ("acoustic_rebuild",reconstructed["acoustic_rebuild"])):
            sample.append(dict(validation=scheme, method=label, observations=int(true111.sum()),
                               mean_approach=approach_masses(p)[true111,1].mean(),
                               mean_heads_and_vocal_given_approach=conditional_composition(p)[true111,3,1].mean(),
                               mean_true_111_probability=p[true111,7].mean()))

    if locked != input_hashes():
        raise RuntimeError("A source prediction table changed during the rebuild.")
    out.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(scores)
    contrast = pd.DataFrame(differences)
    outputs = {
        "scores.csv": result,
        "contrasts.csv": contrast,
        "eight_state_oof.csv": pd.concat(rows, ignore_index=True),
        "true_111_diagnostic.csv": pd.DataFrame(sample),
    }
    for filename, frame in outputs.items():
        frame.to_csv(out / filename, index=False, float_format="%.16g", lineterminator="\n")
    (out / "checks.json").write_text(json.dumps(checks, indent=2) + "\n",
                                     encoding="utf-8", newline="\n")
    manifest = {
        "version": VERSION,
        "scope": "archived_oof_exploratory_rebuild",
        "source_revision_reference": "bf3bcb3dc45cda21ac42a03cb648f3bdd37e96a2",
        "data_sha256": before["input_sha256"],
        "input_sha256": locked,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        "joint_state_code_sha256": sha(ROOT / "q3/joint.py"),
        "libraries": {name: version(name) for name in ("numpy", "pandas", "scikit-learn")},
        "bootstrap_draws": DRAWS,
        "bootstrap_seed": SEED,
        "output_sha256": {name: sha(out / name) for name in (*outputs, "checks.json")},
    }
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n",
                                           encoding="utf-8", newline="\n")
    headline = contrast.loc[contrast.metric.eq("joint_nll") & contrast.subset.eq("all")
                            & contrast.method.eq("acoustic_rebuild")]
    print(headline[["validation", "reference", "delta", "low", "high"]].round(6).to_string(index=False))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    run(parser.parse_args().out)


if __name__ == "__main__":
    main()
