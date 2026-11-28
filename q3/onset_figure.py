"""Plot cumulative group response and responder-only onset in the Q3 scenario."""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from .figures import save
from .joint_figure import CALLS


FIGURE_NAME = "onset"
ENDPOINTS = {"heads": ("首次抬头", 0), "vocal": ("首次发声", 1), "approach": ("首次接近", 2)}
TIME = np.arange(61)
STYLES = ["--", "-", "-.", ":"]


def scenario(table):
    return table.loc[
        table["Context"].eq("commuting")
        & table["Distance"].eq(100)
        & table["Npenguins"].eq(8)
        & table["VocalNcallsBefore"].eq(0)
    ].copy()


def figure_data(out):
    curves = scenario(pd.read_csv(out / "shared_latency" / "representative_curves.csv"))
    curves = curves.loc[curves["endpoint"].isin(ENDPOINTS)].copy()
    if len(curves) != len(CALLS) * len(ENDPOINTS) * len(TIME):
        raise ValueError("Expected 61 seconds per response and playback type.")
    joint = scenario(pd.read_csv(out / "joint_representative.csv")).set_index(
        "CallType", verify_integrity=True
    )
    if set(joint.index) != set(CALLS):
        raise ValueError("The joint distribution must cover all four playback types.")
    events = pd.read_csv(out / "derived_events.csv")
    if not events.groupby("expID")["CallType"].agg(
        lambda x: len(x) == 2 and x.eq("control").sum() == 1
    ).all():
        raise ValueError("Expected one natural playback and one control in each pair.")

    panels = {}
    for name, (_, bit_index) in ENDPOINTS.items():
        states = [f"p_{i:03b}" for i in range(8) if f"{i:03b}"[bit_index] == "1"]
        times = events.loc[events[f"event_{name}"].eq(1), f"time_{name}"].to_numpy(float)
        if not len(times) or not np.isfinite(times).all() or np.any((times < 0) | (times > 60)):
            raise ValueError(f"Invalid observed event times for {name}.")
        pooled = np.mean(times[:, None] <= TIME, axis=0)
        median = int(TIME[np.flatnonzero(pooled >= 0.5)[0]])
        n_control = int((events["CallType"].eq("control") & events[f"event_{name}"].eq(1)).sum())
        n_zero = int(np.count_nonzero(times == 0))
        panels[name] = {
            "n": len(times), "n_control": n_control, "n_zero": n_zero, "median": median, "cdf": pooled,
        }

        for call in CALLS:
            select = curves["endpoint"].eq(name) & curves["CallType"].eq(call)
            rows = curves.loc[select].sort_values("time_s")
            p60 = float(joint.loc[call, states].sum())
            if (
                not np.array_equal(rows["time_s"].to_numpy(), TIME)
                or not np.allclose(rows["p60"], p60, atol=1e-10, rtol=0)
                or not np.allclose(rows["shared_conditional_cdf"], pooled, atol=1e-10, rtol=0)
                or not np.allclose(rows["shared_cdf"], p60 * pooled, atol=1e-10, rtol=0)
            ):
                raise ValueError(f"Shared curves disagree with the events or joint marginal: {name}/{call}.")
            curves.loc[select, "pooled_observed_events"] = len(times)
            curves.loc[select, "control_observed_events"] = n_control
            curves.loc[select, "pooled_observed_zero_times"] = n_zero
            curves.loc[select, "shared_conditional_median_grid_s"] = median

    columns = [
        "Context", "CallType", "Distance", "Npenguins", "VocalNcallsBefore", "endpoint",
        "time_s", "p60", "shared_conditional_cdf", "shared_cdf", "pooled_observed_events",
        "control_observed_events", "pooled_observed_zero_times", "shared_conditional_median_grid_s",
    ]
    return curves[columns], panels


def draw(curves, panels):
    fig, axes = plt.subplots(2, 3, figsize=(7.09, 5.15), sharex=True)
    fig.subplots_adjust(left=0.107, right=0.974, top=0.775, bottom=0.193, hspace=0.47, wspace=0.30)
    fig.text(0.045, 0.956, "首次回应何时出现", fontsize=13, weight="bold", color="#183442")
    fig.text(0.045, 0.909, "赶路 · 100 米 · 每群 8 只 · 播放前未发声", fontsize=8.4, color="#46525c")
    handles = [
        Line2D([], [], color=color, ls=style, marker=marker, ms=3.2, lw=1.45, label=label)
        for (label, color, marker), style in zip(CALLS.values(), STYLES)
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.045, 0.875), ncol=4,
               handletextpad=0.5, columnspacing=1.55, borderaxespad=0, frameon=False, fontsize=8.0)

    upper_limit = max(0.55, min(1.05, float(curves["shared_cdf"].max()) + 0.04))
    for i, (endpoint, (label, _)) in enumerate(ENDPOINTS.items()):
        above, below = axes[:, i]
        for call, style in zip(CALLS, STYLES):
            rows = curves.loc[curves["endpoint"].eq(endpoint) & curves["CallType"].eq(call)]
            rows = rows.sort_values("time_s")
            _, color, marker = CALLS[call]
            above.step(TIME, rows["shared_cdf"], where="post", color=color, ls=style, lw=1.4)
            above.plot(60, rows["shared_cdf"].iloc[-1], color=color, marker=marker, ms=3.4)

        group = panels[endpoint]
        below.step(TIME, group["cdf"], where="post", color="#20394b", lw=1.5)
        if group["cdf"][0] > 0:
            below.plot(0, group["cdf"][0], color="#20394b", marker="o", ms=3.0)
        below.axhline(0.5, ls=(0, (2, 2)), color="#7c8b95", lw=0.65, zorder=0)
        below.vlines(group["median"], 0, 0.5, ls=(0, (2, 2)), color="#7c8b95", lw=0.8)
        below.plot(group["median"], 0.5, color="#345268", marker="o", ms=3.2)
        below.text(0.53, 0.19, f'中位 {group["median"]} 秒', transform=below.transAxes,
                   color="#345268", fontsize=7.5)
        above.set_title(f"{'abc'[i]}  {label}", loc="left", fontsize=9.0, weight="bold", pad=7)
        below.set_title(f"{'def'[i]}  观察到 {group['n']} 次", loc="left", fontsize=9.0,
                        weight="bold", pad=7)
        above.set_ylim(0, upper_limit)
        above.set_yticks([tick for tick in (0, 0.25, 0.5, 0.75, 1) if tick <= upper_limit])
        below.set_ylim(0, 1.05)
        below.set_yticks([0, .5, 1])
        for ax in (above, below):
            ax.set_xlim(-1.8, 62)
            ax.set_xticks([0, 20, 40, 60])
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.tick_params(axis="both", labelsize=7.5, length=2.2)
            ax.grid(axis="y", color="#e5eaee", lw=0.6, zorder=0)
            ax.set_axisbelow(True)

    axes[0, 0].set_ylabel("全体回放累计发生概率", fontsize=8.4)
    axes[1, 0].set_ylabel("已回应群体的条件概率", fontsize=8.4)
    fig.supxlabel("播放后时间（秒）", x=0.54, y=0.106, fontsize=8.5)
    fig.text(0.065, 0.060, "上排为模型预测。下排合并各条件的已回应记录，作为每种行为的共享时间曲线。",
             fontsize=7.2, color="#46525c")
    heads_zero = panels["heads"]["n_zero"]
    control_approaches = panels["approach"]["n_control"]
    fig.text(0.065, 0.031, f"抬头含 {heads_zero} 次零秒记录，海浪试验中记录到 {control_approaches} 次确认接近。",
             fontsize=7.2, color="#46525c")
    return fig


def run(out):
    out = Path(out)
    curves, panels = figure_data(out)
    folder = out / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"],
        "font.size": 8,
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.65,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }):
        save(draw(curves, panels), folder, FIGURE_NAME)
    curves.to_csv(folder / f"{FIGURE_NAME}_source.csv", index=False, lineterminator="\n", float_format="%.12g")


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[1] / "results" / "q3")
