"""Observed structure/value evidence for the acoustic explanation, not a new classifier."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from q1.data import CLASSES, SOURCE_SHA256, load_data


def run(data, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    x = data.copy()
    x["F02_recorded"] = x.F02.notna().astype(int)
    x["PR_recorded"] = x.PulseRate.notna().astype(int)
    x["delta_f"] = (x.F02 - x.F01).abs()
    ratio = x.Fpeak / x.F01
    x["peak_ratio"] = ratio
    x["peak_detuning"] = abs(ratio - np.rint(ratio))
    rows = []
    for second, pulse in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        subset = x[(x.F02_recorded == second) & (x.PR_recorded == pulse)]
        for call in CLASSES:
            n = int((subset.CallType == call).sum())
            rows.append({"F02_recorded": second, "PR_recorded": pulse, "call": call,
                         "count": n, "call_total": int((x.CallType == call).sum()),
                         "pattern_total": len(subset),
                         "fraction_of_call": n / int((x.CallType == call).sum()),
                         "descriptive_call_fraction_in_pattern": n / len(subset) if len(subset) else np.nan})
    patterns = pd.DataFrame(rows)
    patterns.to_csv(out / "recording_patterns.csv", index=False, float_format="%.12g")
    assert patterns["count"].sum() == 108
    observed = []
    for call, group in x.groupby("CallType"):
        for name in ["F01", "F02", "PulseRate", "delta_f", "peak_ratio", "peak_detuning", "Duration"]:
            values = group[name].dropna()
            q = values.quantile([.25, .5, .75]).to_numpy() if len(values) else [np.nan] * 3
            observed.append({"call": call, "measurement": name, "observed_n": len(values),
                             "missing_n": int(group[name].isna().sum()), "q25": q[0],
                             "median": q[1], "q75": q[2]})
    pd.DataFrame(observed).to_csv(out / "conditional_measurements.csv", index=False, float_format="%.12g")
    x[["row_id", "Date", "CallType", "F01", "F02", "PulseRate", "F02_recorded", "PR_recorded",
       "delta_f", "peak_ratio", "peak_detuning"]].to_csv(out / "observed_records.csv", index=False, float_format="%.12g")
    from .resolution import run as resolution_run
    resolution_run(data.copy(), out / "resolution")
    from .dual_grid import run as dual_grid_run
    dual_grid_run(data.copy(), out / "dual_grid")
    status = {"input_sha256": SOURCE_SHA256, "source_rows": len(data),
              "new_classifier_fitted": False, "latent_structure_parameters_fitted": False,
              "measurement_error_estimated": False,
              "observed_pattern_total": int(patterns["count"].sum()),
              "interpretation": "Presence flags are observed recording events, not verified physical absence indicators.",
              "existing_predictive_evidence": "results/q1/research/",
              "new_checks": ["recording-pattern counts", "conditional numeric distributions",
                             "bounded frequency-rounding sensitivity", "within-tv matched dual harmonic grids"],
              "source_code_sha256": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                     for name in ["explanation.py", "resolution.py", "dual_grid.py"]}}
    (out / "manifest.json").write_text(json.dumps(status, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results/q1/acoustic_explanation"))
    args = parser.parse_args()
    result = run(load_data(args.data), args.out)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
