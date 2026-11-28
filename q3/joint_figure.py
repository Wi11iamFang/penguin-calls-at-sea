"""Plot absolute probabilities and matched contrasts for all eight Q3 states."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from .figures import save


STATES = [f"{state:03b}" for state in range(8)]
STATE_LABELS = [
    "均未观察到",
    "仅接近",
    "仅发声",
    "发声及接近",
    "仅抬头",
    "抬头及接近",
    "抬头及发声",
    "三种均有",
]
CALLS = {
    "control": ("海浪对照", "#5D6269", "o"),
    "flat": ("平直型", "#27749B", "s"),
    "mod": ("调制型", "#B85E23", "^"),
    "tv": ("双声型", "#347D67", "D"),
}
FIGURE_NAME = "joint_distribution_100m"


def figure_data(out):
    representatives = pd.read_csv(out / "joint_representative.csv")
    representatives = representatives.loc[
        representatives["Context"].eq("commuting")
        & representatives["Distance"].eq(100)
        & representatives["Npenguins"].eq(8)
        & representatives["VocalNcallsBefore"].eq(0)
    ].set_index("CallType", verify_integrity=True)
    if set(representatives.index) != set(CALLS):
        raise ValueError("The representative condition must contain all four playback types.")

    contrasts = pd.read_csv(out / "joint_contrasts.csv", dtype={"state": str})
    contrasts = contrasts.loc[
        contrasts["Context"].eq("commuting") & contrasts["Distance"].eq(100)
    ].set_index(["CallType", "state"], verify_integrity=True)
    contrast_calls = [call for call in CALLS if call != "control"]
    if set(contrasts.index) != {(call, state) for call in contrast_calls for state in STATES}:
        raise ValueError("Expected an exact contrast for every natural playback and state.")

    rows = []
    for call in CALLS:
        representative = representatives.loc[call]
        probabilities = representative[[f"p_{state}" for state in STATES]].to_numpy(float)
        if np.any(probabilities < 0) or not np.isclose(probabilities.sum(), 1.0, atol=1e-10, rtol=0):
            raise ValueError(f"Invalid eight-state probability distribution for {call}.")
        counts = representative[[f"observed_{state}" for state in STATES]].to_numpy(int)
        if counts.sum() != representative["distance_cell_n"]:
            raise ValueError(f"Eight observed state counts do not match the sample size for {call}.")

        for i, state in enumerate(STATES):
            control = representatives.loc["control", f"p_{state}"]
            p = probabilities[i]
            row = {
                "context": "commuting",
                "distance_m": 100,
                "group_size": 8,
                "pre_playback_calls": 0,
                "call_type": call,
                "state": state,
                "probability_pct": 100 * p,
                "probability_lo_pct": 100 * representative[f"p_{state}_track_lo"],
                "probability_hi_pct": 100 * representative[f"p_{state}_track_hi"],
                "observed_at_distance_n": int(counts[i]),
                "distance_cell_n": int(representative["distance_cell_n"]),
                "exact_condition_n": int(representative["exact_condition_n"]),
                "delta_pp": np.nan,
                "delta_lo_pp": np.nan,
                "delta_hi_pp": np.nan,
            }
            if call != "control":
                contrast = contrasts.loc[(call, state)]
                delta = 100 * (p - control)
                if not np.allclose(
                    [p, control, delta],
                    [contrast["p_call"], contrast["p_control"], contrast["delta_pp"]],
                    atol=1e-9,
                    rtol=0,
                ):
                    raise ValueError(f"Contrast and absolute probabilities disagree for {call}, {state}.")
                row.update(delta_pp=delta, delta_lo_pp=contrast["track_lo"], delta_hi_pp=contrast["track_hi"])
            rows.append(row)
    data = pd.DataFrame(rows)
    probability = data[["probability_lo_pct", "probability_hi_pct"]].to_numpy()
    delta = data.loc[data["call_type"].ne("control"), ["delta_lo_pp", "delta_hi_pp"]].to_numpy()
    for bounds, domain in ((probability, (0, 100)), (delta, (-100, 100))):
        lo, hi = bounds.T
        if not np.isfinite(bounds).all() or np.any(lo > hi) or np.any(lo < domain[0]) or np.any(hi > domain[1]):
            raise ValueError("Invalid 95% interval for the requested panel.")
    return data


def draw(data):
    fig, (absolute, difference) = plt.subplots(1, 2, figsize=(7.09, 4.85), sharey=True)
    fig.subplots_adjust(left=0.275, right=0.972, top=0.760, bottom=0.179, wspace=0.17)
    rows = np.arange(len(STATES))
    offsets = np.linspace(-0.28, 0.28, len(CALLS))
    handles = []
    for offset, (call, (label, color, marker)) in zip(offsets, CALLS.items()):
        values = data.loc[data["call_type"].eq(call)]
        y = rows + offset
        absolute.hlines(y, values["probability_lo_pct"], values["probability_hi_pct"], color=color, lw=0.95)
        absolute.scatter(values["probability_pct"], y, color=color, marker=marker, s=13, zorder=3)
        if call != "control":
            difference.hlines(y, values["delta_lo_pp"], values["delta_hi_pp"], color=color, lw=0.95)
            difference.scatter(values["delta_pp"], y, color=color, marker=marker, s=13, zorder=3)
        n = values["distance_cell_n"].iloc[0]
        handles.append(Line2D([], [], color=color, marker=marker, linestyle="none", markersize=4,
                              label=f"{label}  (n={n})"))

    labels_transform = absolute.get_yaxis_transform()
    for y, state, label in zip(rows, STATES, STATE_LABELS):
        absolute.text(-0.392, y, label, ha="right", va="center", transform=labels_transform,
                      color="#202A33", fontsize=8.5)
        for x, value in zip((-0.318, -0.214, -0.110), state):
            absolute.scatter(x, y, s=15, color="#202A33" if value == "1" else "#D8DFE4",
                             clip_on=False, transform=labels_transform, zorder=4)
    for x, label in zip((-0.318, -0.214, -0.110), ("抬头", "发声", "接近")):
        absolute.text(x, 1.025, label, ha="center", va="bottom", transform=absolute.transAxes,
                      fontsize=7.5, color="#47515B")

    difference.axvline(0, color="#34424D", linewidth=0.7, zorder=1)
    for ax, title in [(absolute, "a  八组合的预测概率"), (difference, "b  相对海浪对照的差值")]:
        ax.set_title(title, loc="left", fontsize=9.3, fontweight="semibold", pad=10)
        ax.set_yticks(rows)
        ax.tick_params(axis="y", left=False, labelleft=False)
        ax.grid(axis="y", color="#E4E9EC", linewidth=0.55)
        ax.set_axisbelow(True)
    absolute.set_ylim(7.58, -0.58)
    absolute.set_xlim(-2, 102)
    absolute.set_xticks([0, 25, 50, 75, 100])
    absolute.set_xlabel("预测概率（%）", labelpad=5)
    delta_extent = data[["delta_lo_pp", "delta_pp", "delta_hi_pp"]]
    left = min(-65.0, delta_extent.min().min() - 4)
    right = max(45.0, delta_extent.max().max() + 4)
    difference.set_xlim(left, right)
    difference.set_xticks(np.arange(np.ceil(left / 30), np.floor(right / 30) + 1) * 30)
    difference.set_xlabel("预测概率差（百分点）", labelpad=5)

    fig.text(0.032, 0.943, "不同回放下的企鹅群行为组合", fontsize=13.5, weight="bold", color="#202A33")
    fig.text(0.032, 0.890, "赶路情境 · 距扬声器 100 米 · 每群 8 只 · 播放前未发声",
             fontsize=8.5, color="#46525C")
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.027, 0.868), ncol=4,
               fontsize=8.0, handletextpad=0.35, columnspacing=1.45, frameon=False)
    fig.text(0.032, 0.060, "点为模型估计，线为自然音轨成簇重抽样的 95% 区间。图例 n 为同情境、距离和刺激的实测次数。",
             fontsize=7.1, color="#46525C")
    exact = data.groupby("call_type", sort=False)["exact_condition_n"].first().reindex(CALLS)
    counts = "、".join(str(n) for n in exact)
    fig.text(0.032, 0.027, f"同时匹配 8 只和播放前未发声的实测次数依图例顺序为 {counts}。",
             fontsize=7.1, color="#46525C")
    return fig


def run(out):
    """Regenerate the main Q3 figure from the archived joint model estimates."""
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
    data.to_csv(directory / f"{FIGURE_NAME}_source.csv", index=False, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "results/q3")
    run(parser.parse_args().out)


if __name__ == "__main__":
    main()
