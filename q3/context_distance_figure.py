"""Compare model-estimated vocal and approach probabilities across Q3 scenarios."""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from .figures import save
from .joint_figure import CALLS, STATES


FIGURE_NAME = "context_distance"
CONTEXTS = {"commuting": "赶路", "searching": "寻找食物", "after": "进食后"}
DISTANCES = (50, 100, 150)
ENDPOINTS = {"vocal": ("含发声", 1), "approach": ("含接近", 2)}


def figure_data(out):
    joint = pd.read_csv(out / "joint_representative.csv")
    selected = joint.loc[
        joint["Context"].isin(CONTEXTS)
        & joint["Distance"].isin(DISTANCES)
        & joint["Npenguins"].eq(8)
        & joint["VocalNcallsBefore"].eq(0)
    ].set_index(["Context", "CallType", "Distance"], verify_integrity=True)
    scenarios = pd.MultiIndex.from_product(
        [CONTEXTS, CALLS, DISTANCES], names=selected.index.names
    )
    if set(selected.index) != set(scenarios):
        raise ValueError("Expected one row for each context, playback and requested distance.")
    selected = selected.reindex(scenarios)
    eight = selected[[f"p_{state}" for state in STATES]].to_numpy()
    observed = selected[[f"observed_{state}" for state in STATES]].to_numpy()
    counts = selected[["distance_cell_n", "exact_condition_n"]].to_numpy()
    if not np.isfinite(eight).all() or (eight < 0).any() or not np.allclose(eight.sum(axis=1), 1):
        raise ValueError("Expected normalized eight-state probabilities.")
    if (
        not np.isfinite(observed).all()
        or (observed < 0).any()
        or not np.equal(observed, np.floor(observed)).all()
        or not np.array_equal(observed.sum(axis=1), counts[:, 0])
        or not ((counts[:, 1] >= 0) & (counts[:, 1] <= counts[:, 0])).all()
    ):
        raise ValueError("Observed state counts disagree with the scenario support.")

    output = []
    for endpoint, (_, bit) in ENDPOINTS.items():
        mask = np.array([state[bit] == "1" for state in STATES])
        total = eight[:, mask].sum(axis=1)
        if not np.allclose(total, selected[f"p_{endpoint}"], atol=1e-10, rtol=0):
            raise ValueError(f"Reported {endpoint} probability disagrees with its eight-state sum.")
        lo = selected[f"p_{endpoint}_track_lo"].to_numpy()
        hi = selected[f"p_{endpoint}_track_hi"].to_numpy()
        if not (np.isfinite(lo) & np.isfinite(hi) & (0 <= lo) & (lo <= hi) & (hi <= 1)).all():
            raise ValueError(f"Invalid natural-track interval for {endpoint}.")
        output.append(
            selected[["distance_cell_n", "exact_condition_n", "distance_extrapolation",
                      "group_extrapolation"]]
            .assign(
                endpoint=endpoint,
                group_size=8,
                pre_playback_calls=0,
                probability_pct=100 * total,
                track_lo_pct=100 * lo,
                track_hi_pct=100 * hi,
                observed_endpoint_at_distance_n=observed[:, mask].sum(axis=1),
            )
            .reset_index()
        )
    return pd.concat(output, ignore_index=True)


def draw(data):
    fig, axes = plt.subplots(2, 3, figsize=(7.09, 4.76), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.123, right=0.972, bottom=0.228, top=0.764, wspace=0.18, hspace=0.25)
    offsets = dict(zip(CALLS, (-10, -3.3, 3.3, 10)))
    max_point = data[["probability_pct", "track_hi_pct"]].max().max()
    ytop = max(80, min(100, np.ceil(max_point / 20) * 20))
    for i, (endpoint, (name, _)) in enumerate(ENDPOINTS.items()):
        for j, (context, label) in enumerate(CONTEXTS.items()):
            ax = axes[i, j]
            values = data.loc[data["endpoint"].eq(endpoint) & data["Context"].eq(context)]
            for row in values.itertuples(index=False):
                _, color, marker = CALLS[row.CallType]
                x = row.Distance + offsets[row.CallType]
                extrapolation = row.distance_extrapolation or row.group_extrapolation
                alpha = 0.58 if extrapolation or row.distance_cell_n == 0 else 0.88
                ax.vlines(x, row.track_lo_pct, row.track_hi_pct, color=color, alpha=alpha, lw=0.82)
                if extrapolation:
                    ax.plot(x, row.probability_pct, marker="x", color=color,
                            markersize=4.3, markeredgewidth=1.1, zorder=3)
                else:
                    fill = color if row.distance_cell_n else "white"
                    ax.plot(x, row.probability_pct, marker=marker, color=color,
                            markerfacecolor=fill, markersize=4.25, markeredgewidth=0.95, zorder=3)
            if i == 0:
                ax.set_title(label, loc="left", fontsize=9.4, fontweight="semibold", pad=7)
            ax.set_xlim(35, 165)
            ax.set_ylim(-3, ytop + 1)
            ax.set_xticks(DISTANCES)
            ax.set_yticks(np.arange(0, ytop + 1, 20))
            ax.grid(axis="y", color="#E1E6E9", linewidth=0.55)
            ax.set_axisbelow(True)
            ax.tick_params(length=2.8, pad=2.8)
        axes[i, 0].set_ylabel(f"{name}的概率（%）", fontsize=8.7, labelpad=6)

    handles = [
        Line2D([], [], color=color, marker=marker, linestyle="none",
               markersize=4.6, label=label)
        for label, color, marker in CALLS.values()
    ]
    fig.text(0.032, 0.942, "不同距离和情境下的发声与接近", fontsize=13.0,
             weight="bold", color="#202A33")
    fig.text(0.032, 0.885, "每群 8 只 · 播放前未发声 · 每项由含该行为的组合概率相加得到",
             fontsize=8.5, color="#46525C")
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.027, 0.860), ncol=4,
               fontsize=8.1, handletextpad=0.3, columnspacing=1.6, frameon=False)
    fig.supxlabel("距扬声器（米）", y=0.153, fontsize=8.8)
    support = data.loc[data["endpoint"].eq("vocal"), "exact_condition_n"].sum()
    fig.text(0.032, 0.109, "点和线为模型估计与自然音轨成簇重抽样的 95% 区间。四种刺激的符号略作横向错开。",
             fontsize=7.1, color="#46525C")
    fig.text(0.032, 0.073, "空心符号表示同情境、距离和刺激无实测。叉号表示距离或群体规模超出对应组的观测范围。",
             fontsize=7.1, color="#46525C")
    fig.text(0.032, 0.037, f"在所示条件中，进一步匹配 8 只和播放前未发声的实测共 {support} 条。",
             fontsize=7.1, color="#46525C")
    return fig


def run(out):
    out = Path(out)
    data = figure_data(out)
    directory = out / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"],
        "font.size": 8,
        "axes.unicode_minus": False,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.65,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }):
        save(draw(data), directory, FIGURE_NAME)
    data.to_csv(directory / f"{FIGURE_NAME}_source.csv", index=False, encoding="utf-8",
                lineterminator="\n", float_format="%.12g")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "results/q3")
    run(parser.parse_args().out)


if __name__ == "__main__":
    main()
