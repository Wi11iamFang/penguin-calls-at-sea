"""Independent read-only checks of Q3 source, tables, and saved predictions.

Only results/q3/validation.json is written. No model is refitted or data repaired.
Run: python -m q3.validate [--require-time]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .audit import load_data, paths, support_for_conditions
from .joint import Joint, STATES, folds

PROBS = [f"p_{k:03b}" for k in range(8)]
KEYS = ["Context", "CallType", "Distance", "Npenguins", "VocalNcallsBefore"]


def validate_shared_latency(out, d, source_sha, check):
    folder = out / "shared_latency"
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    joint_path = out / "joint_representative.csv"
    canonical = joint_path.read_bytes().replace(b"\r\n", b"\n")
    check("shared_latency_source_hash", summary["input_sha256"] == source_sha)
    check("shared_latency_joint_hash", summary["joint_table_sha256"] == hashlib.sha256(canonical).hexdigest())
    joint = pd.read_csv(joint_path)
    curves = pd.read_csv(folder / "representative_curves.csv")
    endpoints = ["heads", "vocal", "approach", "any"]
    marginals = joint.melt(id_vars=KEYS, value_vars=[f"p_{ep}" for ep in endpoints],
                           var_name="endpoint", value_name="joint_p60")
    marginals["endpoint"] = marginals["endpoint"].str.removeprefix("p_")
    series_keys = KEYS + ["endpoint"]
    terminal = curves[curves.time_s.eq(60)].merge(marginals, on=series_keys, validate="one_to_one")
    check("shared_latency_representative_support", len(curves) == len(marginals) * 61
          and len(terminal) == len(marginals) and not curves.duplicated(series_keys + ["time_s"]).any())
    check("shared_latency_joint_terminal",
          np.allclose(terminal[["p60", "shared_cdf", "covariate_cdf"]],
                      terminal[["joint_p60"]].to_numpy(), atol=1e-10, rtol=0))
    predictions = pd.read_csv(folder / "oof_predictions.csv")
    check("shared_latency_outer_coverage", len(predictions) == len(d) * len(endpoints)
          and not predictions.duplicated(["endpoint", "csv_line"]).any()
          and predictions.groupby("expID").fold.nunique().eq(1).all())
    for ep in endpoints:
        observed = d.set_index("csv_line")
        held = predictions.loc[predictions.endpoint.eq(ep)].set_index("csv_line")
        check(f"shared_latency_{ep}_outcome", held.index.is_unique and set(held.index) == set(observed.index)
              and held.event.eq(observed.loc[held.index, f"event_{ep}"]).all()
              and held.expID.eq(observed.loc[held.index, "expID"]).all())
        for name in ("shared", "covariate"):
            cond = held[[f"{name}_G{s}" for s in (0, 3, 10, 30)]].to_numpy()
            uncond = held[[f"{name}_F{s}" for s in (3, 10, 30)]].to_numpy()
            check(f"shared_latency_{ep}_{name}_factorization",
                  np.isfinite(cond).all() and ((cond >= 0) & (cond <= 1)).all()
                  and (np.diff(cond, axis=1) >= -1e-10).all()
                  and np.allclose(uncond, held.p60.to_numpy()[:, None] * cond[:, 1:], atol=1e-10, rtol=0))


def run(root=None, require_time=False):
    source, out = paths(root)
    checks = []
    details = {}

    def check(name, condition, **detail):
        checks.append({"check": name, "passed": bool(condition), **detail})

    def same(a, b, tol=1e-10):
        return np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float),
                           atol=tol, rtol=tol, equal_nan=True)

    def read(name):
        # 'null' is a model name here, not a missing-data code.
        return pd.read_csv(out / name, keep_default_na=False, na_values=[""])

    d = load_data(root)
    derived = read("derived_events.csv")
    audit = json.loads((out / "audit_summary.json").read_text(encoding="utf-8"))
    check("input_sha256_matches_audit", hashlib.sha256(source.read_bytes()).hexdigest() == audit["source_sha256"])
    check("278_rows_139_complete_pairs", len(d) == 278 and d.expID.nunique() == 139
          and d.groupby("expID").Type.agg(lambda x: set(x) == {"call", "control"}).all())
    for c in ["row_id", "csv_line", "h", "v_any", "v_original", "a_flag", "a_time", "state_main",
              "state_original", "state_time", "response_main", "response_original", "event_any", "time_any"]:
        check(f"derived_{c}_traceable_to_raw", len(derived) == len(d) and same(derived[c], d[c]))
    check("pair_track_matches_raw_natural_track", derived.pair_track.equals(d.pair_track))
    check("true_zero_latency_not_no_response", d.loc[d.h.eq(1), "time_heads"].eq(0).sum() == 9)
    check("no_response_is_censored_60", d.loc[d.response_main.eq(0), "time_any"].eq(60).all())
    check("event_conflicts_retained", d.conflict_vocal_definition.sum() == 4 and d.conflict_approach_flag_time.sum() == 5)
    # Recompute paired four-cell summaries directly from raw-derived endpoints.
    pairs = read("paired_comparisons.csv")
    for r in pairs.loc[pairs.stratum.eq("all")].itertuples():
        p = d.pivot(index="expID", columns="Type", values=r.endpoint)
        cells = [int(((p["call"] == a) & (p.control == b)).sum()) for a, b in [(1, 1), (1, 0), (0, 1), (0, 0)]]
        check(f"paired_{r.endpoint}_four_cells", cells == [r.both, r.only_natural, r.only_control, r.neither])
        check(f"paired_{r.endpoint}_difference", same((p["call"] - p.control).mean(), r.paired_difference))
    natural = d.loc[d.Type.eq("call")].set_index("expID")
    control = d.loc[d.Type.eq("control")].set_index("expID").loc[natural.index]
    check("90_distance_2_group_changes", natural.Distance.ne(control.Distance).sum() == 90
          and natural.Npenguins.ne(control.Npenguins).sum() == 2)
    counts = read("audit_eight_state_counts.csv")
    for r in counts.itertuples():
        mask = pd.Series(True, index=d.index)
        for key in r.grouping.split("+"):
            mask &= d[key].eq(getattr(r, key))
        check(f"count_{r.definition}_{r.grouping}_{r.Index}",
              int((d.loc[mask, f"state_{r.definition}"] == r.state).sum()) == r.count
              and int(mask.sum()) == r.total)
    # Every saved probability table has all eight states, including absent 001.
    prob_files = [p for p in out.glob("*.csv") if set(PROBS) <= set(pd.read_csv(p, nrows=0).columns)]
    for p in prob_files:
        t = pd.read_csv(p)
        mat = t[PROBS].to_numpy()
        check(f"probability_simplex_{p.name}", np.isfinite(mat).all() and (mat >= 0).all()
              and (mat <= 1).all() and same(mat.sum(axis=1), 1))
        for nm, mask in [("heads", STATES[:, 0]), ("vocal", STATES[:, 1]),
                         ("approach", STATES[:, 2]), ("any", np.arange(8) > 0)]:
            if f"p_{nm}" in t:
                check(f"marginal_{nm}_{p.name}", same(t[f"p_{nm}"], mat @ mask))
        for c in t:
            if c.startswith("p_") and c.endswith("_lo"):
                high = c[:-3] + "_hi"
                check(f"interval_bounds_{p.name}_{c}", t[c].between(0, 1).all()
                      and t[high].between(0, 1).all() and t[c].le(t[high]).all())
    q4 = read("q4_conditional_probabilities.csv")
    rep = read("joint_representative.csv")
    keyset = lambda t: set(map(tuple, t[KEYS].to_numpy()))
    expected = {(c, k, dist, 8, 0) for c in ["commuting", "searching", "after"]
                for k in ["control", "flat", "mod", "tv"] for dist in range(5, 201, 5)}
    check("q4_complete_480_unique_conditions", len(q4) == 480 and keyset(q4) == expected)
    check("representative_36_unique_conditions", len(rep) == 36
          and keyset(rep) == {x for x in expected if x[2] in [50, 100, 150]})
    check("representative_equals_q4_subset", same(rep.sort_values(KEYS)[PROBS],
          q4.loc[q4.Distance.isin([50, 100, 150])].sort_values(KEYS)[PROBS]))
    independent = support_for_conditions(d, q4[KEYS])
    mapping = {"stratum_n": "support_context_call_n", "distance_cell_n": "support_exact_distance_n",
               "exact_condition_n": "support_exact_all_predictors_n",
               "distance_extrapolation": "distance_extrapolation", "group_extrapolation": "group_size_extrapolation",
               "distance_cell_any": "observed_distance_response_main_n"}
    for saved, fresh in mapping.items():
        check(f"q4_support_{saved}", same(q4[saved], independent[fresh]))
    for s in range(8):
        check(f"q4_observed_state_{s:03b}", same(q4[f"observed_{s:03b}"],
              independent[f"observed_distance_state_{s:03b}_n"]))
    check("after_mod_150_distance_extrapolation", rep.loc[rep.Context.eq("after") & rep.CallType.eq("mod")
          & rep.Distance.eq(150), "distance_extrapolation"].all())
    check("searching_mod_all_group_extrapolation", rep.loc[rep.Context.eq("searching") & rep.CallType.eq("mod"),
          "group_extrapolation"].all())
    # Recreate predictions from stored coefficients, not refitted coefficients.
    meta = json.loads((out / "joint_model.json").read_text(encoding="utf-8"))
    model = Joint(meta["family"], meta["lambda"])
    model.theta = np.array(meta["theta"])
    model.k = len(meta["features"])
    check("stored_model_reproduces_q4", same(model.predict(q4), q4[PROBS]))
    y = d.state_main.to_numpy(int)
    for label, group in [("pair", "expID"), ("track", "pair_track")]:
        f = read(f"joint_{label}_folds.csv").sort_values("row_id")
        check(f"{label}_oof_all_rows_once", len(f) == 278 and f.row_id.is_unique
              and same(f.row_id, np.arange(278)) and same(f.expID, d.expID))
        check(f"{label}_outer_no_pair_leakage", f.groupby("expID").fold.nunique().eq(1).all())
        if label == "track":
            check("track_outer_no_natural_track_leakage", f.groupby("group").fold.nunique().eq(1).all())
        check(f"{label}_five_nonempty_outer_folds", set(f.fold) == set(range(5)))
        score = read(f"joint_{label}_scores.csv").set_index("family")
        preds = {}
        for family in ["bernoulli", "multinomial", "selected", "baseline"]:
            t = read(f"joint_oof_{label}_{family}.csv")
            mat = t[PROBS].to_numpy()
            preds[family] = mat
            check(f"{label}_{family}_oof_row_alignment", same(t.csv_line, d.csv_line)
                  and same(t.expID, d.expID) and same(t.state, y))
            ll = -np.log(np.clip(mat[np.arange(278), y], 1e-15, 1)).mean()
            br = np.square(mat - np.eye(8)[y]).sum(axis=1).mean()
            check(f"{label}_{family}_scores_recomputed", same(ll, score.loc[family, "log_loss"])
                  and same(br, score.loc[family, "brier8"]))
        tune = read(f"joint_{label}_inner_tuning.csv")
        inner_checks = []
        for fold, (tr, te) in enumerate(folds(d, group)):
            check(f"{label}_recorded_outer_fold_{fold}", set(f.loc[f.fold.eq(fold), "row_id"]) == set(te))
            train = d.iloc[tr].reset_index(drop=True)
            for a, b in folds(train, group, 3):
                inner_checks.append(not (set(train.iloc[a].expID) & set(train.iloc[b].expID)))
                inner_checks.append(not (set(train.iloc[a].expID) & set(d.iloc[te].expID)))
                inner_checks.append(not (set(train.iloc[b].expID) & set(d.iloc[te].expID)))
                if label == "track":
                    inner_checks.append(not (set(train.iloc[a].pair_track) & set(train.iloc[b].pair_track)))
            selected = tune.loc[tune.outer_fold.eq(fold)].sort_values(["log_loss", "family", "lambda"]).iloc[0].family
            check(f"{label}_selection_training_scores_fold_{fold}", same(preds["selected"][te], preds[selected][te]))
        check(f"{label}_reconstructed_inner_no_leakage", all(inner_checks))
        observed = read(f"joint_{label}_eight_counts.csv")
        for r in observed.itertuples():
            s = int(str(r.state), 2) if str(r.state) not in ["0"] else 0
            # CSV leading zeros are lost on inference, but decimal text retains bit pattern.
            check(f"{label}_eight_count_{r.Index}", r.observed == int((y == s).sum())
                  and same(r.oof_expected, preds[r.family][:, s].sum()))
        details[f"{label}_scores"] = score.reset_index().to_dict(orient="records")
    delta = read("joint_contrasts.csv")
    check("all_216_representative_state_contrasts", len(delta) == 3 * 3 * 3 * 8)
    for r in delta.itertuples():
        s = int(str(r.state), 2) if str(r.state) != "0" else 0
        a = rep.loc[rep.Context.eq(r.Context) & rep.Distance.eq(r.Distance) & rep.CallType.eq(r.CallType)].iloc[0]
        b = rep.loc[rep.Context.eq(r.Context) & rep.Distance.eq(r.Distance) & rep.CallType.eq("control")].iloc[0]
        check(f"contrast_{r.Index}_from_probabilities", same(r.delta_pp, 100 * (a[f"p_{s:03b}"] - b[f"p_{s:03b}"])))
    details["interval_scope"] = meta["interval_scope"]
    details["time_validation"] = "pending: time table not present yet"
    if (out / "time_representative.csv").exists():
        # Independent timing checks also rederive endpoints from the raw CSV.
        from .time_intensity import time_curves
        time_rep = read("time_representative.csv")
        time_expected = {(c, k, dist, 8, 0, ep) for c, k, dist, _, _ in expected
                         if dist in [50, 100, 150] for ep in ["heads", "vocal", "approach", "any"]}
        time_keys = KEYS + ["endpoint"]
        check("time_144_complete_unique_conditions", len(time_rep) == 144
              and set(map(tuple, time_rep[time_keys].to_numpy())) == time_expected)
        check("time_probability_bounds", time_rep.p60.between(0, 1).all())
        check("time_rmst_bounds", time_rep.rmst60_s.between(0, 60).all()
              and (time_rep.rmst60_s >= 60 * (1-time_rep.p60) - 1e-10).all())
        check("time_median_reached_iff_p60_half", time_rep.median_s.notna().equals(time_rep.p60.ge(.5)))
        check("time_median_valid_window", time_rep.median_s.dropna().between(0, 60).all())
        for value, low, high in [("p60", "p60_low", "p60_high"), ("rmst60_s", "rmst60_low", "rmst60_high")]:
            maxval = 1 if value == "p60" else 60
            check(f"time_{value}_interval_bounds", time_rep[low].between(0, maxval).all()
                  and time_rep[high].between(0, maxval).all() and time_rep[low].le(time_rep[high]).all())
        time_support = support_for_conditions(d, time_rep[KEYS])
        for a, b in [("observed_context_call_n", "support_context_call_n"),
                     ("observed_at_distance_n", "support_exact_distance_n"),
                     ("exact_N8_baseline0_n", "support_exact_all_predictors_n"),
                     ("distance_extrapolation", "distance_extrapolation"),
                     ("group_extrapolation", "group_size_extrapolation")]:
            check(f"time_support_{a}", same(time_rep[a], time_support[b]))
        for ep, flag in [("heads", "h"), ("vocal", "v_any"), ("approach", "a_flag"), ("any", "response_main")]:
            mask = time_rep.endpoint.eq(ep)
            check(f"time_observed_{ep}_counts", same(time_rep.loc[mask, "observed_at_distance_events"],
                  time_support.loc[mask, f"observed_distance_{flag}_n"]))
        check("time_zero_observed_not_missing", time_rep.zero_observed_at_distance.equals(
            time_rep.observed_at_distance_n.gt(0) & time_rep.observed_at_distance_events.eq(0)))
        check("time_missing_observations_have_missing_rates", time_rep.loc[
            time_rep.observed_at_distance_n.eq(0), "observed_at_distance_rate"].isna().all())
        curves = read("survival_representative_curves.csv")
        check("time_8784_curve_points", len(curves) == 144 * 61)
        coefficients = json.loads((out / "time_intensity_coefficients.json").read_text(encoding="utf-8"))
        for ep in ["heads", "vocal", "approach", "any"]:
            m = dict(coefficients[ep]); m["beta"] = np.array(m["beta"])
            r = time_rep.loc[time_rep.endpoint.eq(ep)]
            _, s, p, rmst, med = time_curves(m, r)
            check(f"time_{ep}_stored_model_reproduces_table", same(p, r.p60)
                  and same(rmst, r.rmst60_s) and same(med, r.median_s))
        for key, part in curves.groupby(time_keys):
            part = part.sort_values("time")
            lookup = time_rep
            for c, val in zip(time_keys, key):
                lookup = lookup.loc[lookup[c].eq(val)]
            r = lookup.iloc[0]
            s = part.survival.to_numpy()
            label = "_".join(map(str, key))
            check(f"time_curve_{label}", same(part.time, np.arange(61)) and same(part.cdf, 1-s)
                  and (np.diff(s) <= 1e-10).all() and np.all((s >= 0) & (s <= 1))
                  and same(1-s[-1], r.p60) and same(s[:60].sum(), r.rmst60_s))
        tf = read("time_folds.csv")
        check("time_five_outer_folds", set(tf.fold) == set(range(5)))
        check("time_all_139_pairs_tested_once", tf.loc[tf.role.eq("test"), "expID"].nunique() == 139
              and tf.loc[tf.role.eq("test"), "expID"].value_counts().eq(1).all())
        for fold in range(5):
            tr = set(tf.loc[tf.fold.eq(fold) & tf.role.eq("train"), "expID"])
            te = set(tf.loc[tf.fold.eq(fold) & tf.role.eq("test"), "expID"])
            check(f"time_outer_fold_{fold}_no_pair_leakage", not tr & te and tr | te == set(d.expID))
        toof = read("time_oof_predictions.csv")
        tscore = read("time_validation.csv")
        check("time_oof_all_three_routes", len(toof) == 4*3*278
              and set(toof.model) == {"shared_time_effect", "time_varying_call", "selected_inner"})
        for (ep, family), part in toof.groupby(["endpoint", "model"]):
            part = part.sort_values("csv_line")
            check(f"time_oof_{ep}_{family}_coverage", len(part) == 278 and same(part.csv_line, d.csv_line)
                  and same(part.expID, d.expID) and same(part.event, d[f"event_{ep}"])
                  and same(part.time, d[f"time_{ep}"]))
            for fold in range(5):
                te = tf.loc[tf.fold.eq(fold) & tf.role.eq("test"), "expID"]
                sub = part.loc[part.expID.isin(te)]
                r = tscore.loc[tscore.endpoint.eq(ep) & tscore.model.eq(family) & tscore.fold.eq(fold)].iloc[0]
                check(f"time_oof_{ep}_{family}_{fold}_scores", same(sub.nll.mean(), r.nll)
                      and same(sub.ibs.mean(), r.integrated_brier)
                      and same(np.square(sub.p60-sub.event).mean(), r.brier60))
        # Verify that the selected route is chosen by inner training losses.
        from .time_intensity import splits as time_splits, SEED as TIME_SEED
        for ep in ["heads", "vocal", "approach", "any"]:
            for fold in range(5):
                choice = tscore.loc[tscore.endpoint.eq(ep) & tscore.fold.eq(fold)
                                    & tscore.model.eq("selected_inner")].iloc[0]
                inner = json.loads(choice.inner_scores)
                _, use_nonph, ridge = min(inner)
                family = "time_varying_call" if use_nonph else "shared_time_effect"
                check(f"time_selected_{ep}_{fold}_uses_inner_loss", choice.selected_structure == family
                      and same(choice.ridge, ridge))
                te = tf.loc[tf.fold.eq(fold) & tf.role.eq("test"), "expID"]
                sel = toof.loc[toof.endpoint.eq(ep) & toof.model.eq("selected_inner")
                               & toof.expID.isin(te)].sort_values("csv_line")
                base = toof.loc[toof.endpoint.eq(ep) & toof.model.eq(family)
                                & toof.expID.isin(te)].sort_values("csv_line")
                check(f"time_selected_{ep}_{fold}_matches_route", same(sel[["nll", "ibs", "p60"]],
                      base[["nll", "ibs", "p60"]]))
        for fold in range(5):
            tr_ids = set(tf.loc[tf.fold.eq(fold) & tf.role.eq("train"), "expID"])
            te_ids = set(tf.loc[tf.fold.eq(fold) & tf.role.eq("test"), "expID"])
            train = d.loc[d.expID.isin(tr_ids)].reset_index(drop=True)
            clean = True
            for a, b in time_splits(train, 3, TIME_SEED+17):
                train_ids, valid_ids = set(train.iloc[a].expID), set(train.iloc[b].expID)
                clean &= not train_ids & valid_ids and not train_ids & te_ids and not valid_ids & te_ids
            check(f"time_reconstructed_inner_fold_{fold}_no_leakage", clean)
        final_config = json.loads((out / "time_model_selection.json").read_text(encoding="utf-8"))
        for ep, config in final_config.items():
            candidates = [(loss, structure == "True", ridge)
                          for structure, scores in config["inner_scores_both_structures"].items()
                          for loss, ridge in scores]
            _, nonph, ridge = min(candidates)
            check(f"time_final_{ep}_uses_inner_loss", nonph == config["nonph"] and same(ridge, config["ridge"]))
        projection = read("time_any_projection_exploratory.csv")
        projection_curves = read("time_any_projection_curves.csv")
        consistency = read("time_endpoint_consistency.csv")
        check("time_projection_36_conditions", len(projection) == 36 and keyset(projection) == keyset(rep))
        check("time_projection_2196_curve_points", len(projection_curves) == 36*61)
        for value, low, high, maximum in [("p60", "p60_low", "p60_high", 1),
                                          ("rmst60_s", "rmst60_low", "rmst60_high", 60)]:
            check(f"time_projection_{value}_interval_bounds", projection[low].between(0, maximum).all()
                  and projection[high].between(0, maximum).all() and projection[low].le(projection[high]).all())
        for key, pc in projection_curves.groupby(KEYS):
            pc = pc.sort_values("time")
            raw, projected_table, consistency_row = curves, projection, consistency
            for c, value in zip(KEYS, key):
                raw = raw.loc[raw[c].eq(value)]
                projected_table = projected_table.loc[projected_table[c].eq(value)]
                consistency_row = consistency_row.loc[consistency_row[c].eq(value)]
            r, cr = projected_table.iloc[0], consistency_row.iloc[0]
            cdf = raw.pivot(index="time", columns="endpoint", values="cdf").sort_index()
            lower = cdf[["heads", "vocal", "approach"]].max(axis=1).to_numpy()
            upper = np.minimum(1, cdf[["heads", "vocal", "approach"]].sum(axis=1).to_numpy())
            raw_any = cdf["any"].to_numpy()
            expected_projection = np.clip(raw_any, lower, upper)
            fp = pc.cdf_projected.to_numpy()
            label = "_".join(map(str, key))
            check(f"time_projection_{label}_reproduces_bounds", same(pc.lower_bound, lower)
                  and same(pc.upper_bound, upper) and same(pc.cdf_raw, raw_any)
                  and same(fp, expected_projection))
            check(f"time_projection_{label}_monotone_union", (np.diff(fp) >= -1e-10).all()
                  and (fp >= lower-1e-10).all() and (fp <= upper+1e-10).all()
                  and np.all((fp >= 0) & (fp <= 1)))
            median = int(np.argmax(fp >= .5)) if np.any(fp >= .5) else np.nan
            check(f"time_projection_{label}_summary_recomputed", same(fp[-1], r.p60)
                  and same((1-fp[:60]).sum(), r.rmst60_s) and same(median, r.median_s)
                  and same(raw_any[-1], r.p60_raw)
                  and same((1-raw_any[:60]).sum(), r.rmst60_raw_s))
            changed = np.abs(expected_projection-raw_any) > 1e-12
            violation60 = raw_any[-1] < lower[-1]-1e-12 or raw_any[-1] > upper[-1]+1e-12
            check(f"time_projection_{label}_raw_flags", cr.coherence_violation_60 == violation60
                  and cr.coherence_violation_any_time == changed.any()
                  and same(cr.max_abs_projection_pp, 100*np.max(np.abs(expected_projection-raw_any))))
        bootfile = out / "time_projection_bootstrap.npz"
        check("time_projection_bootstrap_draws_saved", bootfile.exists())
        if bootfile.exists():
            with np.load(bootfile) as z:
                cp, rawp = z["component_p60"], z["raw_any_p60"]
                bp, br, ids = z["projected_p60"], z["projected_rmst"], z["resampled_expids"]
            B = len(bp)
            check("time_projection_bootstrap_shapes", cp.shape == (3, B, 36)
                  and rawp.shape == bp.shape == br.shape == (B, 36) and ids.shape == (B, 139))
            check("time_projection_bootstrap_union_bounds", same(bp, np.clip(rawp, cp.max(axis=0),
                  np.minimum(1, cp.sum(axis=0)))) and np.all((bp >= 0) & (bp <= 1)))
            check("time_projection_bootstrap_rmst_bounds", np.isfinite(br).all()
                  and (br >= 60*(1-bp)-1e-10).all() and (br <= 60).all())
            check("time_projection_bootstrap_p60_interval_recomputed", same(np.quantile(bp, .025, axis=0), projection.p60_low)
                  and same(np.quantile(bp, .975, axis=0), projection.p60_high))
            check("time_projection_bootstrap_rmst_interval_recomputed", same(np.quantile(br, .025, axis=0), projection.rmst60_low)
                  and same(np.quantile(br, .975, axis=0), projection.rmst60_high))
            rng = np.random.default_rng(TIME_SEED+5)
            expected_ids = np.stack([rng.choice(np.array(sorted(d.expID.unique())), 139, replace=True) for _ in range(B)])
            check("time_projection_bootstrap_same_pair_draw_sequence", same(ids, expected_ids))
            details["projection_bootstrap_replicates"] = B
        poof = read("time_any_projection_oof.csv")
        pmetrics = json.loads((out / "time_any_projection_validation.json").read_text(encoding="utf-8"))
        check("time_projection_oof_278_traceable_rows", len(poof) == 278 and same(poof.csv_line, d.csv_line)
              and same(poof.expID, d.expID) and same(poof.event, d.event_any) and same(poof.time, d.time_any))
        op = toof.loc[toof.model.eq("selected_inner")].pivot(index="csv_line", columns="endpoint", values="p60").sort_index()
        op_lower = op[["heads", "vocal", "approach"]].max(axis=1).to_numpy()
        op_upper = np.minimum(1, op[["heads", "vocal", "approach"]].sum(axis=1).to_numpy())
        check("time_projection_oof_p60_recomputed", same(poof.raw_p60, op["any"])
              and same(poof.projected_p60, np.clip(op["any"].to_numpy(), op_lower, op_upper)))
        check("time_projection_oof_brier60_recomputed", same(poof.projected_brier60,
              np.square(poof.projected_p60-poof.event)))
        check("time_projection_oof_summary_recomputed", same(poof.projected_nll.mean(), pmetrics["nll"])
              and same(poof.projected_ibs.mean(), pmetrics["integrated_brier"])
              and same(poof.projected_brier60.mean(), pmetrics["brier60"]))
        details["projection_oof_validation_scope"] = "P60 and Brier60 independently reconstructed from saved selected-inner predictions; NLL/IBS aggregated from per-row values, full OOF curve computation reviewed in source."
        intensity = read("intensity_representative.csv")
        check("intensity_108_complete_rows", len(intensity) == 108
              and intensity.groupby(KEYS).size().eq(3).all())
        check("intensity_positive_count_mean_ge_one", intensity.loc[
            intensity.measure.eq("positive_vocal_count"), "conditional_mean"].dropna().ge(1).all())
        check("intensity_duration_mean_in_0_60", intensity.loc[
            intensity.measure.ne("positive_vocal_count"), "conditional_mean"].dropna().between(0, 60).all())
        # Refitted regressions do not guarantee pointwise monotonic changes.
        duration = intensity.loc[intensity.measure.ne("positive_vocal_count")]
        check("intensity_capped_sensitivity_valid_range", duration.conditional_capped_sensitivity.dropna().between(0, 60).all())
        check("intensity_missing_predictions_explicitly_unsupported", intensity.loc[
            intensity.conditional_mean.isna(), "calltype_no_positive_events"].all())
        check("intensity_control_approach_unidentified", intensity.loc[intensity.CallType.eq("control")
            & intensity.measure.eq("approach_recorded_duration_s"), "conditional_mean"].isna().all())
        details["duration_sensitivity_max_prediction_increase_s"] = float(
            (duration.conditional_capped_sensitivity-duration.conditional_mean).max())
        details["time_validation"] = "144 raw scenarios, 8784 raw curve points, 36 projected-any scenarios, 2196 projected curve points, coefficients, support, nested selection, folds and scores independently checked. Raw independent-any curve consistency violations are preserved and flagged rather than treated as test failures."
    elif require_time:
        check("time_table_present_and_checked", False, reason="Time table missing.")
    if (out / "shared_latency" / "summary.json").is_file():
        validate_shared_latency(out, d, audit["source_sha256"], check)
    elif require_time:
        check("shared_latency_present_and_checked", False, reason="Shared latency comparison missing.")
    report = {"passed": all(c["passed"] for c in checks), "n_checks": len(checks),
              "n_failed": sum(not c["passed"] for c in checks), "checks": checks, "details": details}
    (out / "validation.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ["passed", "n_checks", "n_failed"]}))
    if not report["passed"]:
        for c in checks:
            if not c["passed"]:
                print(c)
        raise AssertionError("Q3 validation failed; see results/q3/validation.json")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-time", action="store_true")
    parser.add_argument("--data", type=Path, help="Path to the original Data02 CSV")
    args = parser.parse_args()
    if args.data is not None:
        os.environ["Q3_DATA02"] = str(args.data.resolve())
    run(require_time=args.require_time)
