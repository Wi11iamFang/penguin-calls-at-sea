"""Show observed Q3 response combinations across matched playback contexts."""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from .figures import CONTEXTS, CN, save
from .joint_figure import STATES, STATE_LABELS


FIGURE_NAME = "observed_combinations"
PLAYBACKS = {"call": "自然叫声", "control": "海浪对照"}


def figure_data(out):
    """Count all eight states within each observed context and playback."""
    fields = [
        "expID", "Context", "Type", "state_main",
        "HeadsUpYesNo", "VocalNcalls", "ApproachYesNo",
    ]
    events = pd.read_csv(Path(out) / "derived_events.csv", usecols=fields)
    if events[fields].isna().any().any():
        raise ValueError("Missing playback identity, context or observed response.")
    if set(events["Context"]) != set(CONTEXTS) or set(events["Type"]) != set(PLAYBACKS):
        raise ValueError("Observed context and playback categories do not match the figure.")

    pairs = events.groupby(["expID", "Type"]).size().unstack(fill_value=0)
    if not pairs.eq(1).all().all() or events.groupby("expID")["Context"].nunique().ne(1).any():
        raise ValueError("Each experiment pair must have one trial per playback in the same context.")

    heads = events["HeadsUpYesNo"].eq(1)
    vocal = events["VocalNcalls"].gt(0)
    approach = events["ApproachYesNo"].eq(1)
    state_number = 4 * heads.astype(int) + 2 * vocal.astype(int) + approach.astype(int)
    if not state_number.eq(events["state_main"]).all():
        raise ValueError("Archived joint states disagree with the three observed responses.")
    events["state"] = state_number.map(lambda state: f"{state:03b}")

    index = pd.MultiIndex.from_product(
        [CONTEXTS, PLAYBACKS, STATES], names=["context", "playback_type", "state"]
    )
    counts = (
        events.groupby(["Context", "Type", "state"]).size()
        .rename_axis(index.names).reindex(index, fill_value=0)
        .rename("count").reset_index()
    )
    counts["trials"] = counts.groupby(["context", "playback_type"])["count"].transform("sum")
    counts["proportion"] = counts["count"] / counts["trials"]
    proportions = counts.groupby(["context", "playback_type"])["proportion"].sum()
    if counts["count"].sum() != len(events) or not np.allclose(proportions, 1.0):
        raise ValueError("Observed state counts must cover all trials and close to one in each group.")
    return counts


def draw(data):
    fig, axes = plt.subplots(1, 3, figsize=(7.09, 4.38), sharey=True)
    fig.subplots_adjust(left=0.234, right=0.973, top=0.714, bottom=0.152, wspace=0.17)
    palette = LinearSegmentedColormap.from_list(
        "response_frequency", ["#F2F7F9", "#D3E9EF", "#76ADC2", "#285C76", "#15394F"]
    )
    ink = "#202A33"
    muted = "#46525C"
    zero_ink = "#515D68"
    rows = np.arange(len(STATES), dtype=float)
    rows[1:] += 0.19

    for index, (ax, context) in enumerate(zip(axes, CONTEXTS)):
        subset = data.loc[data["context"].eq(context)]
        for column, playback in enumerate(PLAYBACKS):
            cells = subset.loc[subset["playback_type"].eq(playback)]
            for row, proportion in zip(rows, cells["proportion"]):
                face = palette(proportion) if proportion > 0 else "#F9FBFC"
                color = "#FFFFFF" if proportion >= 0.62 else ink
                if proportion == 0:
                    color = zero_ink
                ax.add_patch(Rectangle(
                    (column - 0.46, row - 0.46), 0.92, 0.92, linewidth=0, facecolor=face
                ))
                ax.text(column, row, f"{100 * proportion:.1f}" if proportion else "0",
                        ha="center", va="center", fontsize=8.7, color=color,
                        weight="semibold" if proportion >= 0.25 else "normal")

        pair_count = int(subset["trials"].iloc[0])
        context_label = "寻食" if context == "searching" else CN[context]
        ax.set_title(f"{chr(97 + index)}  {context_label}（{pair_count} 对）",
                     loc="left", pad=27, fontsize=10, fontweight="bold", color=ink)
        ax.set_xticks([0, 1], list(PLAYBACKS.values()))
        ax.xaxis.tick_top()
        ax.set_yticks(rows, [f"{s}  {label}" for s, label in zip(STATES, STATE_LABELS)])
        ax.tick_params(axis="both", length=0, labelsize=8.4, pad=5, colors=ink)
        ax.tick_params(axis="y", labelleft=(index == 0))
        ax.set_xlim(-0.50, 1.50)
        ax.set_ylim(rows[-1] + 0.48, -0.48)
        for spine in ax.spines.values():
            spine.set_visible(False)

    fig.text(0.033, 0.948, "自然叫声后，三种情境下都更常记录到行为",
             color=ink, fontsize=13, weight="bold", va="top")
    fig.text(0.033, 0.882, "三种情境中的实测组合分布（%）",
             color=muted, fontsize=9.3, va="top")
    fig.text(0.034, 0.096, "每列以该情境和刺激的全部试次为分母。自然叫声合并三种声型，底色越深代表比例越高。",
             color=muted, fontsize=7.3, va="top")
    fig.text(0.034, 0.056, "同一面板的两列来自同一批回放对。比例按实测记录计算，未调整距离或群体规模。",
             color=muted, fontsize=7.3, va="top")
    return fig


def run(out):
    """Regenerate the observed composition panel from the archived Q3 events."""
    out = Path(out)
    data = figure_data(out)
    figures = out / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }):
        save(draw(data), figures, FIGURE_NAME)
    data.to_csv(figures / f"{FIGURE_NAME}_source.csv", index=False, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "results/q3")
    run(parser.parse_args().out)


if __name__ == "__main__":
    main()
