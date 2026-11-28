"""Rebuild Q4 scenario figures from the exported frozen-model tables."""
from argparse import ArgumentParser
from pathlib import Path
import json
import os
import subprocess
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from q3.figures import save
from q3.joint import STATES
from .timing import SHORE_REFERENCE_SECONDS

CALLS = {"flat": "平直型", "mod": "调制型", "tv": "双声型"}
CONTEXTS = {"commuting": "赶路", "searching": "寻找食物", "after": "进食后"}
COLORS = {"flat": "#3979A8", "mod": "#C87736", "tv": "#50836B"}
GOALS = {"contact": "联系", "recruitment": "招募"}
STATE_NAMES = ["均未观察到", "仅接近", "仅发声", "发声及接近",
               "仅抬头", "抬头及接近", "抬头及发声", "三种均有"]
P_COLS = [f"p_{i:03b}" for i in range(8)]
LOSSES = (0., .10, .20)
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"],
    "font.size": 8,
    "axes.unicode_minus": False,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": .7,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "svg.hashsalt": "q4-signal-scenarios-v1",
}


def _save(fig, folder, name):
    save(fig, folder, name)
    fig.savefig(folder / (name + ".pdf"), facecolor="white",
                metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(folder / (name + ".svg"), facecolor="white", metadata={"Date": None})
    for suffix in (".svg", ".alignment.json"):
        path = folder / (name + suffix)
        path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
    scripts = Path(os.environ.get("NATURE_FIGURE_SCRIPTS",
                                  Path.home() / ".codex/skills/nature-figure/scripts"))
    if scripts.is_dir():
        pdf = folder / (name + ".pdf")
        completed = subprocess.run(
            [sys.executable, str(scripts / "audit_pdf_text.py"), str(pdf), "--min-pt", "7", "--json"],
            check=True, capture_output=True, text=True, encoding="utf-8",
        )
        text_result = json.loads(completed.stdout)
        text_result["pdf"] = pdf.name
        (folder / (name + ".text_audit.json")).write_text(
            json.dumps(text_result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
        )
        collision_path = folder / (name + ".collision.json")
        subprocess.run(
            [sys.executable, str(scripts / "audit_figure_collisions.py"), str(pdf),
             "--json-out", str(collision_path), "--strict"],
            check=True, capture_output=True, text=True, encoding="utf-8",
        )
        collision = json.loads(collision_path.read_text(encoding="utf-8"))
        collision["pdf"] = pdf.name
        collision_path.write_text(json.dumps(collision, indent=2) + "\n", encoding="utf-8", newline="\n")


def _write(frame, folder, name):
    frame.to_csv(folder / (name + "_source.csv"), index=False, lineterminator="\n",
                 float_format="%.16g")


def _read(out):
    tables = {name: pd.read_csv(out / (name + ".csv"))
              for name in ("probabilities", "functions", "time_regions", "boundaries")}
    p = tables["probabilities"][P_COLS].to_numpy()
    if not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(axis=1), 1, atol=1e-11):
        raise ValueError("Q4 eight-state scenario probabilities must be finite and normalized.")
    for i, behavior in enumerate(("heads", "vocal", "approach")):
        if not np.allclose(p @ STATES[:, i], tables["probabilities"]["p_"+behavior], atol=1e-11):
            raise ValueError("The scenario figure requires marginals from the same eight cells.")
    return tables


def _scenario(frame):
    return frame.loc[frame.Context.eq("commuting") & frame.Distance.eq(100)
                     & frame.Npenguins.eq(8) & frame.VocalNcallsBefore.eq(0)].copy()


def signal_response(tables, folder):
    probabilities = _scenario(tables["probabilities"])
    rows = []
    for loss, group in probabilities.groupby("signal_loss"):
        wave = group.loc[group.CallType.eq("control")]
        if len(wave) != 1:
            raise ValueError("One same-condition wave control is required per signal scenario.")
        for call in CALLS:
            natural = group.loc[group.CallType.eq(call)]
            if len(natural) != 1:
                raise ValueError("Incomplete same-condition signal scenarios.")
            for goal, field in (("contact", "p_vocal"), ("recruitment", "p_approach")):
                rows.append({"signal_loss": loss, "CallType": call, "goal": goal,
                             "natural_probability": natural.iloc[0][field],
                             "control_probability": wave.iloc[0][field],
                             "excess_pp": 100*(natural.iloc[0][field]-wave.iloc[0][field])})
    functional = pd.DataFrame(rows)
    base = probabilities.loc[probabilities.CallType.eq("tv") & np.isclose(probabilities.signal_loss, 0)]
    stressed = probabilities.loc[probabilities.CallType.eq("tv") & np.isclose(probabilities.signal_loss, .2)]
    if len(base) != 1 or len(stressed) != 1:
        raise ValueError("The eight-state contrast needs both 0% and 20% loss.")
    states = pd.DataFrame({"state": [f"{i:03b}" for i in range(8)],
                           "baseline_pct": base[P_COLS].to_numpy()[0]*100,
                           "signal_loss_20_pct": stressed[P_COLS].to_numpy()[0]*100})
    fig, axes = plt.subplots(1, 2, figsize=(7.09, 4.10))
    fig.subplots_adjust(left=.09, right=.976, bottom=.20, top=.74, wspace=.55)
    fig.text(.045, .95, "信号损失怎样进入行为概率", fontsize=13, fontweight="bold", color="#183442")
    fig.text(.045, .905, "赶路 · 100 米 · 每群 8 只 · 播放前未发声 · 60 秒观察窗",
             fontsize=8.3, color="#46525C")
    a, b = axes
    for call in CALLS:
        for goal, linestyle in (("contact", "-"), ("recruitment", "--")):
            part = functional.loc[functional.CallType.eq(call) & functional.goal.eq(goal)].sort_values("signal_loss")
            a.plot(part.signal_loss*100, part.excess_pp, color=COLORS[call], ls=linestyle,
                   marker="o" if goal == "contact" else "s", markersize=3.2, lw=1.4)
    a.axhline(5, color="#8E959A", lw=.8, ls=":")
    a.set_title("a  相对海浪的功能净差", loc="left", fontsize=9.3, fontweight="bold")
    a.set_xlabel("声学保真度相对损失（%）")
    a.set_ylabel("概率差（百分点）")
    a.set_xticks([0, 5, 10, 15, 20])
    a.set_xlim(-.6, 20.6)
    a.set_ylim(0, max(50, np.ceil(functional.excess_pp.max()/10)*10))
    a.grid(axis="y", color="#E8ECEF", linewidth=.5)
    for i, row in states.iterrows():
        b.plot([row.baseline_pct, row.signal_loss_20_pct], [i, i], color="#BAC3C8", lw=1.1)
    b.scatter(states.baseline_pct, np.arange(8), color="#66717A", marker="o", s=15, label="基准")
    b.scatter(states.signal_loss_20_pct, np.arange(8), color=COLORS["tv"], marker="D", s=16, label="损失20%")
    b.set_yticks(np.arange(8), STATE_NAMES, fontsize=7.4)
    b.set_ylim(7.5, -.5)
    b.set_xlim(-1, max(55, np.ceil(states[["baseline_pct", "signal_loss_20_pct"]].max().max()/10)*10+1))
    b.set_xlabel("八格预测概率（%）")
    b.set_title("b  双声型的完整分布", loc="left", fontsize=9.3, fontweight="bold")
    b.grid(axis="y", color="#E8ECEF", linewidth=.5)
    b.legend(loc="upper right", bbox_to_anchor=(1., 1.25), frameon=False,
             fontsize=7.4, ncol=2, columnspacing=.8)
    handles = [Line2D([], [], color=COLORS[call], lw=1.5, label=name) for call, name in CALLS.items()]
    handles.extend([Line2D([], [], color="#303B44", ls="-", lw=1.2, label="联系"),
                    Line2D([], [], color="#303B44", ls="--", lw=1.2, label="招募")])
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.045, .87), ncol=5,
               frameon=False, columnspacing=1.2, handlelength=1.8, fontsize=7.7)
    fig.text(.045, .075, "冻结模型情景点估计。声学输入直接改变接近边际，其他行为经条件搭配传递。", fontsize=7.2, color="#46525C")
    fig.text(.045, .037, "虚线水平参照为额外5个百分点。保真门槛另用于判定范围，不改变图中预测。", fontsize=7.2, color="#46525C")
    _save(fig, folder, "signal_response")
    _write(functional, folder, "signal_response")
    _write(states, folder, "signal_state")


def time_signal_regions(tables, folder):
    frame = tables["time_regions"]
    time_field = next((field for field in ("available_time_s", "time_s", "available_time") if field in frame), None)
    if time_field is None:
        raise ValueError("Time-region table lacks the available-time coordinate.")
    frame = frame.loc[np.isclose(frame.tau, .6) & frame.goal.isin(GOALS)].copy()
    if "Context" in frame:
        frame = _scenario(frame)
    fig, axes = plt.subplots(2, 3, figsize=(7.09, 4.9), sharex=True, sharey=True)
    fig.subplots_adjust(left=.105, right=.977, bottom=.205, top=.78, wspace=.17, hspace=.30)
    fig.text(.045, .955, "多久之内的回应还能达到要求", fontsize=13, fontweight="bold", color="#183442")
    fig.text(.045, .911, "赶路 · 100 米 · 8 只 · 保真门槛0.60 · 净增益门槛5个百分点",
             fontsize=8.1, color="#46525C")
    fig.legend(handles=[Patch(facecolor="#5A8F99", label="信号与净增益均达标"),
                        Patch(facecolor="#EDF1F3", label="未同时达标"),
                        Line2D([], [], color="#8B5E3C", ls="--", lw=1.1, label="27.05秒时间参照")],
               loc="upper left", bbox_to_anchor=(.045, .872), ncol=3, frameon=False, fontsize=7.5)
    cmap = ListedColormap(["#EDF1F3", "#5A8F99"])
    for i, (goal, label) in enumerate(GOALS.items()):
        for j, (call, name) in enumerate(CALLS.items()):
            part = frame.loc[frame.goal.eq(goal) & frame.CallType.eq(call)]
            if part.duplicated([time_field, "signal_loss"]).any():
                raise ValueError("Duplicate coordinates in the time/signal pass region.")
            matrix = part.pivot(index=time_field, columns="signal_loss", values="pass").sort_index()
            if matrix.isna().any().any():
                raise ValueError("Incomplete pass-region grid.")
            axes[i, j].pcolormesh(matrix.columns.to_numpy()*100, matrix.index.to_numpy(),
                                 matrix.to_numpy(dtype=int), cmap=cmap, vmin=0, vmax=1, shading="nearest")
            axes[i, j].axhline(SHORE_REFERENCE_SECONDS, color="#8B5E3C", ls="--", lw=1.1)
            axes[i, j].set_title(f"{chr(97+3*i+j)}  {name} · {label}", loc="left", fontsize=8.8, fontweight="bold")
            axes[i, j].set_xlim(0, 20)
            axes[i, j].set_ylim(0, 60)
            axes[i, j].set_xticks([0, 10, 20])
            axes[i, j].set_yticks([0, 20, 40, 60])
    axes[0, 0].set_ylabel("可用反应时间（秒）")
    axes[1, 0].set_ylabel("可用反应时间（秒）")
    fig.supxlabel("声学保真度相对损失（%）", y=.135, fontsize=9)
    fig.text(.045, .075, "色块为导出网格上的情景判定。时间曲线由原60秒窗内的已回应记录估计。", fontsize=7.2, color="#46525C")
    fig.text(.045, .039, "27.05秒来自岸上警戒损失的全量迁移假设，用于检验时间压力的量级。", fontsize=7.2, color="#46525C")
    _save(fig, folder, "time_signal_regions")
    _write(frame, folder, "time_signal_regions")


def functional_ranges(tables, folder):
    frame = tables["boundaries"]
    time_field = next((field for field in ("available_time_s", "available_time", "time_s") if field in frame), None)
    if time_field is None:
        raise ValueError("Boundary table lacks available time.")
    frame = frame.loc[frame.goal.isin(GOALS) & np.isclose(frame.tau, .5)
                      & frame.signal_loss.map(lambda value: any(np.isclose(value, loss) for loss in LOSSES))].copy()
    fig, axes = plt.subplots(2, 3, figsize=(7.09, 5.35), sharex=True, sharey=True)
    fig.subplots_adjust(left=.115, right=.978, bottom=.265, top=.77, wspace=.18, hspace=.22)
    fig.text(.045, .957, "连续达标范围先被什么限制", fontsize=13, fontweight="bold", color="#183442")
    fig.text(.045, .913, "每群 8 只 · 保真门槛0.50 · 额外回应至少5个百分点",
             fontsize=8.2, color="#46525C")
    handles = [Line2D([], [], color=COLORS[c], lw=2, label=n) for c, n in CALLS.items()]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.045,.873), ncol=3, frameon=False, fontsize=7.7)
    labels = [f"{CALLS[call]}  {int(loss*100)}%" for call in CALLS for loss in LOSSES]
    marks = {"acoustic": "s", "behavior": "o", "both": "D", "support_boundary": ">"}
    for i, (goal, name) in enumerate(GOALS.items()):
        for j, (context, label) in enumerate(CONTEXTS.items()):
            ax = axes[i, j]
            for call_idx, call in enumerate(CALLS):
                for k, loss in enumerate(LOSSES):
                    rows = frame.loc[frame.Context.eq(context) & frame.CallType.eq(call)
                                     & frame.goal.eq(goal) & np.isclose(frame.signal_loss, loss)]
                    if len(rows) != 2:
                        raise ValueError("Expected the 60s and shortened-time range per scenario.")
                    for row in rows.to_dict("records"):
                        short = row[time_field] < 59.999
                        y = 3*call_idx+k + (.13 if short else -.13)
                        state = row["joint_status"]
                        color = COLORS[call]
                        if state in ("unsupported", "below_near"):
                            ax.scatter(-12, y, marker="x" if state == "unsupported" else "|",
                                       color=color, s=20, linewidths=1.1)
                            continue
                        radius = row["joint_radius_m"]
                        lo = row["support_min_m"]
                        ax.plot([lo, radius], [y, y], color=color, lw=.75, alpha=.46 if short else .8)
                        marker = ">" if state == "right_censored" else marks.get(row["limiter"], "D")
                        ax.plot(radius, y, marker=marker, color=color, ms=4.2,
                                mfc="white" if short else color, markeredgewidth=1)
            ax.axvline(0, color="#C1C9CF", lw=.6)
            ax.set_xlim(-20, 205)
            ax.set_ylim(8.6, -.6)
            ax.set_xticks([0, 50, 100, 150, 200])
            ax.set_yticks(range(9), labels, fontsize=7)
            ax.grid(axis="x", color="#E8ECEF", linewidth=.5)
            ax.set_title(f"{chr(97+3*i+j)}  {label} · {name}", loc="left", fontsize=8.8, fontweight="bold")
    fig.supxlabel("从该组支持近端起的连续达标端点（米）", y=.19, fontsize=8.6)
    legend = [
        Line2D([],[],color="#425664",marker="o",ls="none",label="60秒",ms=4),
        Line2D([],[],color="#425664",marker="o",mfc="white",ls="none",label="27.05秒",ms=4),
        Line2D([],[],color="#425664",marker="s",ls="none",label="声学限制",ms=4),
        Line2D([],[],color="#425664",marker="o",ls="none",label="行为限制",ms=4),
        Line2D([],[],color="#425664",marker=">",ls="none",label="到支持远端仍达标",ms=4),
    ]
    fig.legend(handles=legend, loc="lower left", bbox_to_anchor=(.045,.107), ncol=5,
               frameon=False, fontsize=7.1, columnspacing=1.2, handletextpad=.35)
    fig.text(.045,.066,"左侧 × 表示条件无支持，| 表示近端已失败。行内百分数为信号损失。",fontsize=7.2,color="#46525C")
    fig.text(.045,.032,"图中线段为连续模型范围，点为首次失效或支持边界；所有门槛与时间均为情景设定。",fontsize=7.2,color="#46525C")
    _save(fig, folder, "functional_ranges")
    _write(frame, folder, "functional_ranges")


def render(out):
    out = Path(out)
    folder = out / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    tables = _read(out)
    with plt.rc_context(STYLE):
        signal_response(tables, folder)
        time_signal_regions(tables, folder)
        functional_ranges(tables, folder)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "results/q4/signal_scenarios")
    render(parser.parse_args().out)
