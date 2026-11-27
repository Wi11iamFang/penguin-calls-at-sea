"""Small, task-separated manuscript figures from the frozen Q1 result tables.

No model is fitted here. All observations are retained except that an unknown
pulse rate cannot be displayed as a paired (frequency difference, pulse) point.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


WIDTH_IN = 180 / 25.4
COLORS = {"flat": "#2F6F6B", "mod": "#BD793B", "tv": "#6975A9"}
MARKERS = {"flat": "o", "mod": "s", "tv": "^"}
DISPLAY = {"flat": "Flat", "mod": "Modulated", "tv": "Two-voice"}
MODEL_LABELS = {
    "A_common": "Common measurements",
    "A_order": "+ Peak / fundamental ratio",
    "A_detuning": "+ Integer-harmonic deviation",
    "A_harmonic": "+ Both harmonic expressions",
    "A_full": "+ Harmonic and spectral shape",
    "A_additive": "Additive probability model",
    "B_flags": "Observation flags only",
    "B_common_flags": "Common measurements + flags",
    "B_common_flags_values": "Common + flags + measured values",
}


def _style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8.5,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.linewidth": .7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 1,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })


def _save(fig, directory: Path, stem: str, source: pd.DataFrame) -> dict:
    """Save fixed-size vector/raster outputs and final single-panel geometry."""
    fig.canvas.draw()
    if len(fig.axes) != 1:
        raise ValueError("This contract supports single-panel figures only.")
    renderer = fig.canvas.get_renderer()
    axes = fig.axes[0]
    rect = axes.get_window_extent(renderer)
    scale = 72 / fig.dpi
    layout = {
        "verdict": "NOT APPLICABLE",
        "reason": "One rendered plot-area; no multi-panel alignment comparison.",
        "plot_area_count": 1,
        "canvas_mm": [float(x * 25.4) for x in fig.get_size_inches()],
        "plot_area_pt": [float(v * scale) for v in rect.bounds],
    }
    (directory / f"{stem}.alignment.json").write_text(
        json.dumps(layout, indent=2) + "\n", encoding="utf-8"
    )
    # Do not crop: retain the 180 mm canvas and the inspected printed font sizes.
    fig.savefig(directory / f"{stem}.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(directory / f"{stem}.svg", metadata={"Date": None})
    fig.savefig(directory / f"{stem}.png", dpi=300)
    source.to_csv(directory / f"{stem}.source.csv", index=False, float_format="%.12g")
    plt.close(fig)
    return {"stem": stem, "formats": ["pdf", "svg", "png"],
            "source_rows": len(source), "alignment": "not_applicable_single_panel"}


def _cue_plane(cues: pd.DataFrame, directory: Path) -> dict:
    required = ["row_id", "date", "call", "F01", "ratio", "detuning"]
    source = cues[required].copy()
    if len(source) != 108 or source.row_id.nunique() != 108:
        raise ValueError("The cue plot must preserve all 108 unique recordings.")
    if not np.isfinite(source[["F01", "ratio", "detuning"]].to_numpy()).all():
        raise ValueError("Common-measurement cue coordinates must be finite.")
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 108 / 25.4))
    fig.subplots_adjust(left=.13, right=.97, bottom=.16, top=.82)
    for value in (1, 2, 3, 4):
        ax.axhline(value, color="#D8DFE2", linestyle=(0, (2, 3)), linewidth=.7, zorder=0)
    for call in ("flat", "mod", "tv"):
        part = source[source.call == call]
        ax.scatter(part.F01, part.ratio, s=28, marker=MARKERS[call],
                   color=COLORS[call], alpha=.82, edgecolors="white", linewidths=.35,
                   label=f"{DISPLAY[call]} (n={len(part)})", zorder=3)
    ax.set(xlabel="First fundamental F01 (Hz)",
           ylabel="Dominant-frequency ratio Fpeak / F01",
           xlim=(210, 345), ylim=(.5, 5.2),
           xticks=[220, 250, 280, 310, 340], yticks=[1, 2, 3, 4, 5])
    fig.suptitle("Observed pitch and relative peak position", x=.13, y=.965,
                 ha="left", fontsize=10, fontweight="bold")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.015), ncol=3,
              frameon=False, handletextpad=.4, columnspacing=1.3, borderaxespad=0)
    return _save(fig, directory, "cue_plane", source)


def _beat_consistency(pairs: pd.DataFrame, directory: Path) -> dict:
    required = ["row_id", "date", "F01", "F02", "delta_f", "PulseRate"]
    source = pairs[required].copy()
    complete = source.dropna(subset=["delta_f", "PulseRate"])
    if len(source) != 24 or len(complete) != 20 or complete.date.nunique() != 9:
        raise ValueError("Expected 24 two-voice calls, including 20 complete pairs on nine dates.")
    if not np.isfinite(complete[["delta_f", "PulseRate"]].to_numpy()).all():
        raise ValueError("Observed beat coordinates must be finite.")
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 116 / 25.4))
    fig.subplots_adjust(left=.13, right=.97, bottom=.16, top=.83)
    ax.plot([0, 70], [0, 70], color="#7A858B", linestyle=(0, (4, 3)),
            linewidth=1, label="Ideal two-frequency relation", zorder=1)
    ax.scatter(complete.delta_f, complete.PulseRate, s=32, marker="^", color=COLORS["tv"],
               edgecolors="white", linewidths=.35, label="Observed paired values (n=20)", zorder=3)
    discrepancy = (complete.PulseRate - complete.delta_f).abs()
    labelled = complete.loc[discrepancy.nlargest(3).index]
    for row in labelled.itertuples():
        # Row IDs identify measurements for review; they are not outlier labels.
        ax.annotate(str(int(row.row_id)), (row.delta_f, row.PulseRate),
                    xytext=(6, 6), textcoords="offset points", fontsize=8,
                    color="#414950", ha="left", va="bottom")
    ax.set(xlabel="Absolute difference |F02 - F01| (Hz)", ylabel="Measured pulse rate (Hz)",
           xlim=(0, 70), ylim=(0, 70), xticks=np.arange(0, 71, 10), yticks=np.arange(0, 71, 10))
    ax.set_aspect("equal", adjustable="box")
    fig.suptitle("Observed pulse rates deviate from the ideal beat relation", x=.13, y=.965,
                 ha="left", fontsize=10, fontweight="bold")
    ax.legend(loc="lower left", bbox_to_anchor=(-.01, 1.02), ncol=1,
              frameon=False, handletextpad=.5, borderaxespad=0, labelspacing=.35)
    meta = _save(fig, directory, "beat_consistency", source)
    meta.update({"plotted_rows": len(complete), "unplottable_missing_pulse": 4,
                 "annotated_original_row_ids": [int(x) for x in labelled.row_id]})
    return meta


def _score_plot(scores: pd.DataFrame, task: str, directory: Path) -> dict:
    models = (["A_common", "A_order", "A_detuning", "A_harmonic", "A_full", "A_additive"]
              if task == "A" else ["B_flags", "B_common_flags", "B_common_flags_values"])
    source = scores[(scores.validation == "date_holdout") & scores.model.isin(models)].copy()
    if len(source) != 2 * len(models) or set(source.rule) != {"ordinary", "balanced"}:
        raise ValueError(f"Expected two decision rules for every task {task} model.")
    if not (source.n == 108).all() or source.duplicated(["model", "rule"]).any():
        raise ValueError("Score rows must represent the same 108 held-out recordings once per rule.")
    if not source.balanced_accuracy.between(0, 1).all():
        raise ValueError("Balanced accuracy must be in [0, 1].")
    source["plot_order"] = source.model.map({m: i for i, m in enumerate(models)})
    source = source.sort_values(["plot_order", "rule"])
    fig, ax = plt.subplots(figsize=(WIDTH_IN, (105 if task == "A" else 85) / 25.4))
    fig.subplots_adjust(left=.42, right=.96, bottom=.19, top=.77)
    y = np.arange(len(models))
    ordinary = source[source.rule == "ordinary"].set_index("model").loc[models].balanced_accuracy.to_numpy() * 100
    balanced = source[source.rule == "balanced"].set_index("model").loc[models].balanced_accuracy.to_numpy() * 100
    for yy, left, right in zip(y, ordinary, balanced):
        ax.plot([left, right], [yy, yy], color="#B8C3C9", linewidth=1.2, zorder=1)
    ax.scatter(ordinary, y, color="#285E74", marker="o", s=30, zorder=3)
    ax.scatter(balanced, y, color="#B87532", marker="^", s=34, zorder=4)
    ax.set(xlim=(0, 100), xticks=np.arange(0, 101, 20), yticks=y,
           yticklabels=[MODEL_LABELS[m] for m in models],
           xlabel="Leave-date-out balanced accuracy (%)", ylim=(len(models)-.5, -.5))
    ax.tick_params(axis="y", length=0, pad=8)
    ax.xaxis.grid(True, color="#E6EBED", linewidth=.65)
    ax.set_axisbelow(True)
    title = ("Task A | Cues from common acoustic measurements" if task == "A"
             else "Task B | Label prediction under the recorded protocol")
    fig.suptitle(title, x=.04, y=.965, ha="left", fontsize=10, fontweight="bold")
    handles = [Line2D([], [], marker="o", color="#285E74", linestyle="none", markersize=5,
                      label="Ordinary decision"),
               Line2D([], [], marker="^", color="#B87532", linestyle="none", markersize=5.5,
                      label="Training-prior-adjusted decision")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.04, .90),
               frameon=False, ncol=2, handletextpad=.4, columnspacing=1.8)
    stem = "common_measurement_scores" if task == "A" else "recorded_protocol_scores"
    return _save(fig, directory, stem, source)


def run(out: Path) -> dict:
    """Render four source-linked, single-panel figures from completed results."""
    out = Path(out)
    directory = out / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    _style()
    cues = pd.read_csv(out / "cues.csv")
    pairs = pd.read_csv(out / "beat_pairs.csv")
    scores = pd.read_csv(out / "scores.csv")
    figures = [_cue_plane(cues, directory), _beat_consistency(pairs, directory),
               _score_plot(scores, "A", directory), _score_plot(scores, "B", directory)]
    captions = """# Figure captions

## Observed pitch and relative peak position

Each point is one of the 108 measured calls (flat 44, modulated 40, two-voice 24), from 16 recording dates. The horizontal axis is F01 and the vertical axis is Fpeak/F01. Colours and symbols identify recorded call types. Dashed integer guides are coordinate references, not fitted decision boundaries. All observations are retained without jitter; coincident points may overlap. This descriptive view separates absolute pitch from relative peak position. It does not establish what cues a penguin hears. Source: `cue_plane.source.csv`.

## Within-two-voice beat consistency

Paired frequency difference and pulse rate are available for 20 of the 24 two-voice recordings, across nine dates. The remaining four lack a pulse-rate observation and are retained in the source table but cannot appear as paired points. The dashed identity line is the ideal two-frequency beat relation, not a fitted biological law. The three largest absolute deviations are labelled with original one-based recording IDs; none is removed or assigned a different harmonic multiple. There is no confidence band because this is a raw-measurement check, not a fitted calibration. Source: `beat_consistency.source.csv`.

## Task A scores from common acoustic measurements

Balanced accuracy is the unweighted mean of the three class recalls, computed from 108 pooled out-of-fold recordings over 16 held-out dates. Models appear in the predeclared comparison order, not score rank. Circles use the largest original probability; triangles divide the same probabilities by training class priors before deciding. Connecting segments show a change of decision rule, not a biological effect. Point estimates have no inferred error bars; the separately saved date-paired comparisons describe conditional uncertainty for fixed predictions. These dates have been used in prior research iterations. Cross-year results remain in the result tables. Source: `common_measurement_scores.source.csv`.

## Task B scores from the recorded-table protocol

The same leave-date-out units and two decision rules are used, but the input can now reveal whether F02 and PulseRate were recorded. Numeric-value models fit imputation values only on training data. The task concerns already measured tables under their recording protocol, not recognition from an unknown waveform. A high score does not establish that the fields can be obtained without prior call-type decisions. No task A/B winner ranking is implied, and no fabricated confidence interval is shown. Source: `recorded_protocol_scores.source.csv`.
"""
    (directory / "captions.md").write_text(captions, encoding="utf-8")
    manifest = {
        "backend": "Python/Matplotlib", "width_mm": 180,
        "figures": figures,
        "inputs": {name: hashlib.sha256((out / name).read_bytes()).hexdigest()
                   for name in ("cues.csv", "beat_pairs.csv", "scores.csv")},
        "qa_scope": "Single-panel geometry captured; external PDF text/collision and visual review recorded separately.",
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    print(json.dumps(run(parser.parse_args().out), indent=2))
