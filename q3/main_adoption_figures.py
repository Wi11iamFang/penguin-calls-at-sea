"""Draw the two Q3 manuscript panels from the adopted model without refitting."""
import os
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from .context_distance_figure import CONTEXTS, DISTANCES, ENDPOINTS
from .figures import save
from .joint_figure import CALLS, STATES, STATE_LABELS


RESULTS = Path(__file__).resolve().parents[1] / "results/q3"
KEYS = ["Context", "CallType", "Distance", "Npenguins", "VocalNcallsBefore"]
CELLS = [f"p_{state}" for state in STATES]
SUPPORT = ["distance_cell_n", "exact_condition_n", "group_extrapolation", "distance_extrapolation"]
INK = "#20323E"
QUIET = "#465966"


def figure_data(directory):
    rows = pd.read_csv(directory / "joint_representative.csv").set_index(KEYS, verify_integrity=True)
    interface = pd.read_csv(directory / "q4_conditional_probabilities.csv").set_index(KEYS, verify_integrity=True)
    keys = pd.MultiIndex.from_product([CONTEXTS, CALLS, DISTANCES, [8], [0]], names=KEYS)
    rows = rows.loc[keys]
    fields = CELLS + ["p_vocal", "p_approach", "model_version"] + SUPPORT
    pd.testing.assert_frame_equal(rows[fields], interface.loc[keys, fields])
    if not rows["model_version"].eq("q3-hunting-gate-model-v1").all():
        raise ValueError("The figures require the adopted hunting-gate fit.")
    joint = rows[CELLS].to_numpy()
    if np.any(joint < 0) or not np.allclose(joint.sum(axis=1), 1, atol=1e-10, rtol=0):
        raise ValueError("Invalid joint probability table.")
    if not np.array_equal(rows[[f"observed_{s}" for s in STATES]].sum(axis=1), rows["distance_cell_n"]):
        raise ValueError("Inconsistent distance-cell sample sizes.")

    distance = []
    for endpoint, (_, bit) in ENDPOINTS.items():
        marginal = rows[[f"p_{s}" for s in STATES if s[bit] == "1"]].sum(axis=1)
        if not np.allclose(marginal, rows[f"p_{endpoint}"], atol=1e-10, rtol=0):
            raise ValueError(f"Marginal no longer agrees with the joint model: {endpoint}")
        distance.append(rows[SUPPORT].assign(endpoint=endpoint, probability_pct=100 * marginal).reset_index())

    commuting = rows.xs(("commuting", 100, 8, 0), level=["Context", "Distance", "Npenguins", "VocalNcallsBefore"])
    representative = []
    for state in STATES:
        probability = 100 * commuting[f"p_{state}"]
        difference = (probability - probability.loc["control"]).mask(probability.index == "control")
        representative.append(commuting[SUPPORT].assign(
            Context="commuting", Distance=100, Npenguins=8, VocalNcallsBefore=0, state=state,
            probability_pct=probability, delta_pp=difference,
        ).reset_index())
    return pd.concat(representative, ignore_index=True), pd.concat(distance, ignore_index=True)


def joint_figure(data):
    fig, axes = plt.subplots(1, 2, figsize=(7.09, 4.30))
    fig.subplots_adjust(left=.22, right=.977, top=.735, bottom=.18, wspace=.16)
    absolute = LinearSegmentedColormap.from_list("absolute", ["#F6F9FA", "#99C2C1", "#559398"])
    contrast = LinearSegmentedColormap.from_list("contrast", ["#84ADCA", "#F6F8F7", "#E8A167"])
    panels = [
        ("probability_pct", list(CALLS), "a   组合概率（%）", absolute, 0, 100),
        ("delta_pp", list(CALLS)[1:], "b   相对海浪的变化（百分点）", contrast, -45, 45),
    ]
    for ax, (field, calls, title, cmap, low, high) in zip(axes, panels):
        grid = data.pivot(index="state", columns="CallType", values=field).loc[STATES, calls].to_numpy()
        ax.imshow(grid, cmap=cmap, vmin=low, vmax=high, aspect="auto", interpolation="nearest")
        for i, j in np.ndindex(grid.shape):
            number = grid[i, j]
            value = f"{number:.1f}" if field == "probability_pct" else f"{number:+.1f}"
            ax.text(j, i, value, va="center", ha="center", fontsize=8.7, color=INK)
        ax.set_xticks(range(len(calls)), [CALLS[c][0].removesuffix("对照") for c in calls])
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(STATES)), STATE_LABELS)
        ax.tick_params(axis="y", labelleft=ax is axes[0], pad=7)
        ax.tick_params(axis="both", length=0)
        ax.set_title(title, loc="left", pad=10, fontsize=9.7, weight="bold", color=INK)
        ax.set_xticks(np.arange(.5, len(calls) - .5), minor=True)
        ax.set_yticks(np.arange(.5, len(STATES) - .5), minor=True)
        ax.grid(which="minor", color="white", lw=1.2)
        ax.tick_params(which="minor", length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.text(.035, .936, "自然叫声改变了哪些行为组合？", fontsize=14, weight="bold", color=INK)
    fig.text(.035, .866, "赶路情境 · 距扬声器 100 米 · 每群 8 只 · 播放前未发声", fontsize=9, color=QUIET)
    counts = data.groupby("CallType").first().loc[list(CALLS)]
    distance_n = "、".join(str(n) for n in counts["distance_cell_n"])
    exact_n = "、".join(str(n) for n in counts["exact_condition_n"])
    fig.text(.035, .100, "左图每列合计为 100%（显示值经四舍五入）。右图暖色表示高于海浪，冷色表示低于海浪。", fontsize=7.6, color=QUIET)
    fig.text(.035, .046, f"按左图列序，同情境、刺激和距离实测 {distance_n} 次。进一步匹配群体规模与播放前状态为 {exact_n} 次。", fontsize=7.5, color=QUIET)
    return fig


def context_figure(data):
    fig, axes = plt.subplots(2, 3, figsize=(7.09, 5.85), sharex=True, sharey="row")
    fig.subplots_adjust(left=.12, right=.971, top=.754, bottom=.36, wspace=.18, hspace=.21)
    offsets = dict(zip(CALLS, [-3, -1, 1, 3]))
    for j, (context, title) in enumerate(CONTEXTS.items()):
        for i, (endpoint, (label, _)) in enumerate(ENDPOINTS.items()):
            ax = axes[i, j]
            subset = data.loc[data["Context"].eq(context) & data["endpoint"].eq(endpoint)]
            for call, (name, color, marker) in CALLS.items():
                values = subset.loc[subset["CallType"].eq(call)].sort_values("Distance")
                x = values["Distance"].to_numpy() + offsets[call]
                y = values["probability_pct"].to_numpy()
                ax.plot(x, y, color=color, lw=.95, alpha=.72)
                for k, row in enumerate(values.itertuples()):
                    outside = row.group_extrapolation or row.distance_extrapolation
                    ax.plot(x[k], y[k], marker="x" if outside else marker, color=color, ms=5,
                            mew=1.15, mfc=color if row.distance_cell_n else "white")
                if i == 1:
                    row_index = list(CALLS).index(call)
                    counts_y = .234 - row_index * .035
                    if j == 0:
                        fig.text(.030, counts_y, name, va="center", fontsize=7.6, color=color)
                    for row in values.itertuples():
                        # The counts align with the three labelled distances of each column.
                        where = ax.get_position().x0 + ax.get_position().width * (row.Distance - 38) / 124
                        fig.text(where, counts_y, str(row.distance_cell_n), ha="center", va="center",
                                 fontsize=7.6, color=QUIET)
            if i == 0:
                ax.set_title(title, loc="left", fontsize=10.5, weight="bold", pad=8, color=INK)
            if j == 0:
                ax.set_ylabel(f"{label}（%）", fontsize=8.5, labelpad=5)
            ax.set_xlim(38, 162)
            ax.set_xticks(DISTANCES)
            ax.set_ylim(-2, 82 if i == 0 else 33)
            ax.set_yticks([0, 20, 40, 60, 80] if i == 0 else [0, 10, 20, 30])
            ax.tick_params(length=2, pad=2.5)
            ax.grid(axis="y", color="#DFE6E9", lw=.55)
            ax.set_axisbelow(True)
    fig.text(.030, .948, "发声与接近如何随距离改变？", fontsize=14, weight="bold", color=INK)
    fig.text(.030, .898, "每群 8 只 · 播放前未发声 · 两行分别加总含相应行为的四个组合", fontsize=8.8, color=QUIET)
    handles = [Line2D([], [], color=color, marker=marker, lw=.95, ms=4.5, label=name)
               for name, color, marker in CALLS.values()]
    fig.legend(handles=handles, ncol=4, loc="upper left", bbox_to_anchor=(.020, .882),
               frameon=False, fontsize=8, handlelength=1.5, columnspacing=2)
    fig.text(.030, .274, "各距离的实测次数", fontsize=8.3, weight="bold", color=INK)
    fig.text(.969, .274, "距离单位为米", fontsize=7.6, color=QUIET, ha="right")
    fig.text(.030, .066, "点为模型预测。空心点表示该距离无实测，叉号优先标记群体规模或距离超出观测范围。", fontsize=7.4, color=QUIET)
    exact_n = data.loc[data["endpoint"].eq("vocal"), "exact_condition_n"].sum()
    fig.text(.030, .029, f"表中按情境、刺激和距离计数。进一步匹配 8 只及播放前未发声，全部 36 个条件合计 {exact_n} 次实测。", fontsize=7.4, color=QUIET)
    return fig


def main():
    os.environ.setdefault("SOURCE_DATE_EPOCH", "0")
    out = RESULTS / "main_adoption_figures"
    joint, distance = figure_data(RESULTS / "conditional_gate_trial")
    out.mkdir(exist_ok=True)
    with plt.rc_context({
        "font.family": "sans-serif", "font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"],
        "font.size": 8, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#52636E",
        "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": .65,
        "axes.unicode_minus": False, "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "q3-adoption",
    }):
        for name, data, draw in [("joint_distribution_100m", joint, joint_figure),
                                 ("context_distance", distance, context_figure)]:
            save(draw(data), out, name)
            data.to_csv(out / f"{name}_source.csv", index=False, float_format="%.12g", lineterminator="\n")


if __name__ == "__main__":
    main()
