"""Render the independent acoustic evidence shown directly in the root README.

Read existing acoustic-check artifacts; never refit a model or change results.
Run ``python -m q1.readme_figures`` from the repository root.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[1]
PURPLE = "#6975A9"
NEUTRAL = "#ABB1B8"
DARK = "#30353B"
ACCENT = "#AD5E3A"


def _write_json(path: Path, content: dict) -> None:
    path.write_text(json.dumps(content, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8", newline="\n")


def _validate_sources(source: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    paired = pd.read_csv(source / "paired_distances.csv")
    permutations = pd.read_csv(source / "permutations.csv")
    summary = json.loads((source / "summary.json").read_text(encoding="utf-8"))
    blocks = pd.read_csv(source / "date_blocks.csv")
    assert len(paired) == summary["n"] == 24
    assert len(permutations) == summary["permutations"] == 3999
    assert paired["row_id"].is_unique
    assert paired["row_id"].tolist() == summary["source_row_ids"]
    assert paired["date"].nunique() == summary["dates"] == 9
    observed_blocks = paired.groupby("date").size().sort_index()
    recorded_blocks = blocks.set_index("date")["tv_records"].sort_index()
    assert observed_blocks.equals(recorded_blocks)
    columns = ["distance_F01_hz", "distance_F02_hz", "distance_union_hz", "improvement_hz"]
    assert np.isfinite(paired[columns].to_numpy()).all()
    assert (paired[columns].to_numpy() >= 0).all()
    np.testing.assert_allclose(
        paired["distance_union_hz"],
        np.minimum(paired["distance_F01_hz"], paired["distance_F02_hz"]),
    )
    improvement = paired["distance_F01_hz"] - paired["distance_union_hz"]
    np.testing.assert_allclose(improvement, paired["improvement_hz"])
    np.testing.assert_allclose(improvement.mean(), summary["observed_mean_improvement_hz"])
    assert int((improvement > 0).sum()) == summary["second_grid_closer_count"] == 11
    shuffled = permutations["mean_improvement_hz"].to_numpy()
    assert np.isfinite(shuffled).all()
    np.testing.assert_allclose(shuffled.mean(), summary["null_mean_improvement_hz"])
    np.testing.assert_allclose(
        np.quantile(shuffled, [0.025, 0.975]),
        [summary["null_reference_quantiles_hz"]["q025"], summary["null_reference_quantiles_hz"]["q975"]],
    )
    count = int((shuffled >= improvement.mean()).sum())
    assert count == summary["null_at_least_observed_count"]
    np.testing.assert_allclose((count + 1) / (len(shuffled) + 1), summary["one_sided_conditional_permutation_p"])
    return paired, permutations, summary


def _check_rendered_alignment(fig, axes, out: Path, audit_scripts: Path | None) -> None:
    """Always measure this fixed equal-grid layout; optionally run extended QA."""
    fig.canvas.draw()
    width, height = fig.get_size_inches() * 72
    rectangles = [np.array(ax.get_position().extents) * [width, height, width, height] for ax in axes]
    first, second = rectangles
    deviation = max(
        abs(first[1] - second[1]), abs(first[3] - second[3]),
        abs((first[2] - first[0]) - (second[2] - second[0])),
    )
    assert deviation <= 1.5, f"Panel alignment differs by {deviation:.3f} pt"
    assert first[2] < second[0], "Panel plot areas overlap"
    qa = out / "qa"
    qa.mkdir(parents=True, exist_ok=True)
    _write_json(qa / "q1_dual_grid.layout.json", {
        "figure_points": [float(width), float(height)],
        "plot_areas_points": [r.tolist() for r in rectangles],
        "max_equal_edge_or_width_deviation_pt": float(deviation),
        "tolerance_pt": 1.5,
        "status": "pass",
    })
    if audit_scripts is not None:
        sys.path.insert(0, str(audit_scripts.resolve()))
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(
            fig, json_out=qa / "q1_dual_grid.alignment.json",
            tolerance_pt=1.5, gutter_tolerance_pt=1.5,
            require_panel_labels=True, strict=True,
        )


def render_dual_grid(source: Path, out: Path, audit_scripts: Path | None = None) -> None:
    paired, permutations, summary = _validate_sources(source)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8.5, "axes.labelsize": 9, "xtick.labelsize": 8,
        "ytick.labelsize": 8, "legend.fontsize": 8, "axes.linewidth": 0.7,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.facecolor": "white",
        "svg.hashsalt": "penguin-q1-dual-grid-v1",
    })
    fig, axes = plt.subplots(1, 2, figsize=(180 / 25.4, 100 / 25.4))
    fig.subplots_adjust(left=0.10, right=0.975, bottom=0.25, top=0.80, wspace=0.50)
    left, right = axes

    # All 24 paired calls; deterministic horizontal spreading reveals overlaps.
    offset = np.linspace(-0.09, 0.09, len(paired))
    for (_, row), shift in zip(paired.iterrows(), offset):
        improves = row["improvement_hz"] > 0
        color = PURPLE if improves else NEUTRAL
        x = [0 + shift, 1 + shift]
        y = [row["distance_F01_hz"], row["distance_union_hz"]]
        left.plot(x, y, color=color, linewidth=0.8, alpha=0.75, zorder=1)
        left.scatter(x, y, s=16, c=color, edgecolors="white", linewidths=0.25, zorder=2)
    left.set(xlim=(-0.30, 1.30), ylim=(-6, 140), ylabel="Peak-to-grid distance (Hz)")
    left.set_xticks([0, 1], ["First grid", "Both grids"])
    left.set_yticks([0, 40, 80, 120])
    left.tick_params(axis="x", length=0, pad=7)
    left.legend(handles=[
        Line2D([0], [0], color=PURPLE, marker="o", markersize=4, linewidth=0.8,
               label=f"Improved: {summary['second_grid_closer_count']}/24 calls"),
        Line2D([0], [0], color=NEUTRAL, marker="o", markersize=4, linewidth=0.8,
               label="Unchanged: 13/24 calls"),
    ], loc="upper left", bbox_to_anchor=(-0.03, -0.23), borderaxespad=0,
        frameon=False, handlelength=1.6, labelspacing=0.5)

    values = permutations["mean_improvement_hz"].to_numpy()
    # Fixed 1 Hz bins, covering every permutation; reference interval in caption.
    bins = np.arange(np.floor(values.min()), np.ceil(values.max()) + 1.01, 1)
    heights, _, _ = right.hist(values, bins=bins, color=NEUTRAL, edgecolor="white", linewidth=0.5)
    ymax = float(np.ceil(heights.max() / 100) * 100 + 100)
    observed = summary["observed_mean_improvement_hz"]
    right.axvline(observed, color=ACCENT, linewidth=1.5, linestyle="--", ymax=0.75)
    right.text(observed, ymax * 0.81, f"Observed\n{observed:.2f} Hz", color=ACCENT,
               ha="center", va="bottom", fontsize=8.5, linespacing=1.4)
    right.set(xlim=(min(10, np.floor(values.min()) - 1), max(38, np.ceil(values.max()) + 1)),
              ylim=(0, ymax), xlabel="Mean distance reduction (Hz)", ylabel="Permutations (count)")
    right.set_xticks([10, 20, 30])
    right.set_yticks(np.arange(0, ymax + 1, 200))
    right.text(0.0, -0.23, "Date-matched null: mean 24.49 Hz", transform=right.transAxes,
               va="top", fontsize=8)
    right.text(0.0, -0.33, "One-sided permutation p = 0.0005", transform=right.transAxes,
               va="top", fontsize=8)

    for ax, letter, title, subtitle in zip(
        axes, ["a", "b"], ["Observed pairing", "Extra-grid control"],
        ["24 two-voice calls · 9 dates", "3,999 within-date shuffles"],
    ):
        ax.annotate(letter, xy=(0, 1), xycoords="axes fraction", xytext=(-28, 21),
                    textcoords="offset points", weight="bold", size=10, va="bottom")
        ax.annotate(title, xy=(0, 1), xycoords="axes fraction", xytext=(0, 21),
                    textcoords="offset points", weight="bold", size=9.5, va="bottom", color=DARK)
        ax.annotate(subtitle, xy=(0, 1), xycoords="axes fraction", xytext=(0, 7),
                    textcoords="offset points", size=8.5, va="bottom", color=DARK)

    _check_rendered_alignment(fig, axes, out, audit_scripts)
    stem = out / "q1_dual_grid"
    fig.savefig(stem.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(stem.with_suffix(".svg"), metadata={"Date": None})
    fig.savefig(stem.with_suffix(".png"), dpi=600)
    plt.close(fig)

    # Match the repository's LF policy before hashing, including on Windows.
    svg = stem.with_suffix(".svg")
    svg.write_text(svg.read_text(encoding="utf-8"), encoding="utf-8", newline="\n")

    files = ["paired_distances.csv", "permutations.csv", "summary.json", "date_blocks.csv"]
    _write_json(stem.with_suffix(".provenance.json"), {
        "figure": "q1_dual_grid", "question": "Observed second-grid pairing versus date-matched control",
        "source_files": {name: hashlib.sha256((source / name).read_bytes()).hexdigest() for name in files},
        "plot_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "calls": len(paired), "dates": summary["dates"], "permutations": len(permutations),
        "exclusions": [], "imputation": False, "classifier_fitted": False,
        "pair_horizontal_spread": "Deterministic offsets from -0.09 to +0.09; no vertical changes",
        "histogram_bin_width_hz": 1, "observed_mean_reduction_hz": observed,
        "null_reference_quantiles_hz": summary["null_reference_quantiles_hz"],
        "permutation_p": summary["one_sided_conditional_permutation_p"],
        "exports": {ext: hashlib.sha256(stem.with_suffix(f".{ext}").read_bytes()).hexdigest()
                    for ext in ("pdf", "svg", "png")},
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "results/q1/acoustic_explanation/dual_grid")
    parser.add_argument("--out", type=Path, default=ROOT / "docs/figures")
    parser.add_argument("--audit-scripts", type=Path,
                        help="Optional directory containing the extended panel-alignment auditor")
    args = parser.parse_args()
    render_dual_grid(args.source, args.out, args.audit_scripts)


if __name__ == "__main__":
    main()
