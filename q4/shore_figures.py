"""Plot onshore activity evidence and video-level time propagation for Q4."""
from argparse import ArgumentParser
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .figures import STYLE, _save, _write

ACTIVITIES = {
    "vigilance": "警戒", "preening": "理羽", "laying": "躺卧",
    "standing": "站立", "shaking": "抖动", "locomotion": "移动", "fight": "争斗",
}
ENDPOINTS = {"heads": "抬头", "vocal": "发声", "approach": "接近"}
POOLED = "#B2763F"
MIXTURE = "#397E84"
BASE = "#56616B"


def _validate_shore(tables):
    individuals = tables["individual_evidence"]
    if len(individuals) != 100 or individuals.duplicated(["video", "individual"]).any():
        raise ValueError("Expected 100 distinct enrolled onshore individuals.")
    if individuals.budget_observed.sum() != 67:
        raise ValueError("Expected 67 observed complete activity budgets.")
    budgets = tables["video_budgets"]
    if budgets.video.nunique() != 19 or len(budgets) != 19:
        raise ValueError("Expected all 19 onshore videos.")
    if budgets.n_scored.sum() != 67 or budgets.n_enrolled.sum() != 100:
        raise ValueError("Onshore video and individual denominators disagree.")
    activity = tables["activity_shifts"].rename(columns={"low_95_pp": "lo_pp", "high_95_pp": "hi_pp"}).copy()
    activity["behavior"] = activity["behavior"].str.removesuffix("_count")
    if set(activity.behavior) != set(ACTIVITIES) or len(activity) != 14:
        raise ValueError("Expected all seven activities for both post-baseline phases.")
    if not np.isfinite(activity[["difference_pp", "lo_pp", "hi_pp"]]).all().all():
        raise ValueError("Expected finite video-level shift estimates and intervals.")
    return activity


def shore_evidence(tables, folder):
    activity = _validate_shore(tables)
    evidence = tables["individual_evidence"]
    score = pd.to_numeric(evidence.score, errors="coerce")
    if not set(score.dropna()).issubset({-1, 1, 2, 3, 4}):
        raise ValueError("Unexpected onshore response score.")
    details = []
    for label, val in (("−1", -1), ("1", 1), ("2", 2), ("3", 3), ("4", 4), ("评分缺失", np.nan)):
        mask = score.eq(val) if np.isfinite(val) else score.isna()
        complete = int(evidence.loc[mask, "budget_observed"].sum())
        details.append(dict(score=label, total=int(mask.sum()), observed_budget=complete,
                            missing_budget=int(mask.sum())-complete))
    selection = pd.DataFrame(details)
    if selection.total.sum() != 100 or selection.observed_budget.sum() != 67:
        raise ValueError("Response-score figure does not preserve the enrolled denominator.")

    phase_values = list(activity.phase.unique())
    during = next((v for v in phase_values if str(v).lower() in ("playback", "during", "during_minus_before")), None)
    after = next((v for v in phase_values if str(v).lower() in ("post_playback", "post", "after", "after_minus_before")), None)
    if during is None or after is None:
        raise ValueError(f"Unsupported phase labels: {phase_values}")
    fig, axes = plt.subplots(1, 2, figsize=(7.09, 4.18))
    fig.subplots_adjust(left=.115, right=.975, bottom=.28, top=.735, wspace=.48)
    fig.text(.045, .952, "岸上警戒增加，哪些活动与个体被留下", fontsize=12.4,
             fontweight="bold", color="#183442")
    fig.text(.045, .906, "19段视频 · 100只入组个体 · 67只具有完整三期扫描",
             fontsize=8.1, color="#46525C")

    a, b = axes
    for phase, color, offset, label in (
        (during, MIXTURE, -.12, "播放中−播放前"),
        (after, POOLED, .12, "播放后−播放前"),
    ):
        sub = activity.loc[activity.phase.eq(phase)].set_index("behavior").loc[list(ACTIVITIES)]
        y = np.arange(7)+offset
        a.hlines(y, sub.lo_pp, sub.hi_pp, color=color, lw=1)
        a.scatter(sub.difference_pp, y, color=color, s=18, marker="o" if phase == during else "s", label=label, zorder=3)
    a.axvline(0, color="#A8B1B8", lw=.7)
    a.set_yticks(range(7), list(ACTIVITIES.values()))
    a.set_ylim(6.55, -.55)
    a.set_xlim(-40, 65)
    a.set_xticks([-30, 0, 30, 60])
    a.grid(axis="y", lw=.5, color="#E8ECEF")
    a.set_xlabel("七项活动份额变化（百分点）")
    a.set_title("a  完整个体的活动预算", loc="left", fontweight="bold", fontsize=9.0)
    a.legend(loc="upper left", bbox_to_anchor=(-.05,1.26), frameon=False, fontsize=7.2, ncol=2,
             handlelength=1.4, columnspacing=.8)

    y = np.arange(len(selection))
    b.barh(y, selection.observed_budget, color="#6A9BA2", label="完整预算", height=.58)
    b.barh(y, selection.missing_budget, left=selection.observed_budget, color="#C08756",
           label="预算缺失", height=.58)
    for index, row in selection.iterrows():
        b.text(row.total+1, index, str(row.total), va="center", fontsize=7.4, color="#38434C")
    b.set_yticks(y, selection.score)
    b.set_ylim(len(selection)-.45, -.55)
    b.set_xlim(0, max(50, selection.total.max()+8))
    b.set_xlabel("个体数")
    b.set_ylabel("原表反应评分")
    b.set_title("b  完整预算覆盖了谁", loc="left", fontweight="bold", fontsize=9.0)
    b.legend(loc="upper left", bbox_to_anchor=(-.05,1.26), frameon=False, fontsize=7.2, ncol=2,
             handlelength=1.3, columnspacing=.8)
    fig.text(.045,.125,"左图先在视频内平均完整个体，再对18段可评分视频等权；线为视频重抽样95%区间。",
             fontsize=7.1,color="#46525C")
    fig.text(.045,.081,"右图保留全部100只及原表评分代码，缺失单列；代码含义仍待原研究代码本核对。",
             fontsize=7.1,color="#46525C")
    fig.text(.045,.037,"累计扫描提供阶段份额；缺少逐扫描顺序和同步发声标注，活动份额向海上机会的转换另设情景。",
             fontsize=7.1,color="#46525C")
    _save(fig, folder, "shore_evidence")
    _write(activity, folder, "shore_activity")
    _write(selection, folder, "shore_selection")


def video_time_transfer(tables, folder):
    retention = tables["video_time_retention"]
    selected = retention.loc[np.isclose(retention.eta, 1)]
    time_field = "effective_time_s"
    per_video = selected[["video", time_field]].drop_duplicates()
    if per_video.video.nunique() != 18 or len(per_video) != 18:
        raise ValueError("Expected one full-transfer time for each of the 18 scored videos.")
    comparison = tables["time_method_comparison"]
    cmp = comparison.loc[np.isclose(comparison.eta, 1)].set_index("endpoint").loc[list(ENDPOINTS)]
    if (cmp.pooled_time_s.nunique() != 1 or cmp.mean_video_time_s.nunique() != 1
            or not np.allclose(cmp.difference_pp, 100*(cmp.mixture_retention-cmp.pooled_retention))):
        raise ValueError("Time-aggregation comparison disagrees with its exported differences.")
    ranges = tables["shore_boundaries"]
    use = ranges.loc[
        ranges.Context.eq("commuting") & ranges.CallType.eq("flat")
        & ranges.goal.eq("recruitment") & np.isclose(ranges.tau, .5)
        & (np.isclose(ranges.signal_loss, 0)|np.isclose(ranges.signal_loss, .2))
        & ranges.eta.isin([0,1])
    ].copy()
    use = use.loc[(use.eta.eq(1)) | (use.eta.eq(0) & use.aggregation.eq("pooled"))]
    if len(use) != 6 or use.duplicated(["signal_loss", "eta", "aggregation"]).any():
        raise ValueError("Expected baseline, pooled and mixture range for each of two signal losses.")

    fig, axes = plt.subplots(1,3,figsize=(7.09,4.15))
    fig.subplots_adjust(left=.11,right=.977,bottom=.28,top=.74,wspace=.55)
    fig.text(.045,.954,"保留逐视频差异，时间影响会怎样改变",fontsize=12.5,
             fontweight="bold",color="#183442")
    fig.text(.045,.908,"岸上向海上全量迁移情景 · 同一共享首发时钟 · 各视频等权",
             fontsize=8.2,color="#46525C")
    handles = [
        Line2D([],[],color=BASE,marker="o",ls="none",ms=4,label="60秒基准"),
        Line2D([],[],color=POOLED,marker="s",ls="none",ms=4,label="先平均预算"),
        Line2D([],[],color=MIXTURE,marker="D",ls="none",ms=4,label="逐视频传播后平均"),
    ]
    fig.legend(handles=handles,loc="upper left",bbox_to_anchor=(.045,.866),ncol=3,
               frameon=False,fontsize=7.3,columnspacing=1.4,handletextpad=.5)

    a,b,c = axes
    times=np.sort(per_video[time_field].to_numpy())
    cumulative=np.arange(1,len(times)+1)/len(times)
    a.step(np.r_[0,times,60],np.r_[0,cumulative,1],where="post",color=MIXTURE,lw=1.4)
    a.scatter(times,cumulative,color=MIXTURE,s=8,zorder=3)
    a.axvline(cmp.pooled_time_s.iloc[0],color=POOLED,ls="--",lw=1)
    a.set_xlim(0,60);a.set_ylim(0,1.025)
    a.set_xticks([0,20,40,60]);a.set_yticks([0,.5,1])
    a.yaxis.set_major_formatter(PercentFormatter(1))
    a.set_xlabel("有效时间（秒）");a.set_ylabel("累计视频比例")
    a.set_title("a  可用时间分布",loc="left",fontsize=8.7,fontweight="bold")
    a.grid(axis="y",lw=.5,color="#E8ECEF")

    for j,(ep,label) in enumerate(ENDPOINTS.items()):
        row=cmp.loc[ep]
        b.plot([row.pooled_retention*100,row.mixture_retention*100],[j,j],color="#BCC5CB",lw=1.1)
        b.plot(row.pooled_retention*100,j,marker="s",color=POOLED,ms=4.4)
        b.plot(row.mixture_retention*100,j,marker="D",color=MIXTURE,ms=4.4)
    b.set_yticks(range(3),ENDPOINTS.values());b.set_ylim(2.5,-.5)
    b.set_xlim(min(85,np.floor(cmp.mixture_retention.min()*20)*5)-1,101)
    b.set_xticks([85,90,95,100]);b.set_xlabel("窗内启动保留（%）")
    b.set_title("b  聚合顺序影响保留",loc="left",fontsize=8.7,fontweight="bold")
    b.grid(axis="x",lw=.5,color="#E8ECEF")

    styles=[(0,"pooled",BASE,"o",-.16),(1,"pooled",POOLED,"s",0),(1,"video_mixture",MIXTURE,"D",.16)]
    for j,loss in enumerate((0,.2)):
        for eta,aggregation,color,marker,offset in styles:
            row=use.loc[np.isclose(use.signal_loss,loss)&use.eta.eq(eta)&use.aggregation.eq(aggregation)].iloc[0]
            if row.joint_status!="crossing" or not np.isfinite(row.joint_radius_m):
                raise ValueError("This representative comparison needs finite first-crossing ranges.")
            c.plot(row.joint_radius_m,j+offset,marker=marker,color=color,ms=4.5)
    c.set_yticks([0,1],["无信号损失","信号损失20%"],fontsize=7.2)
    c.set_ylim(1.5,-.5);c.set_xlim(25,75);c.set_xticks([30,50,70]);c.set_xlabel("招募连续端点（米）")
    c.set_title("c  平直型 · 赶路",loc="left",fontsize=8.7,fontweight="bold")
    c.grid(axis="x",lw=.5,color="#E8ECEF")

    fig.text(.045,.132,f"18段视频有效时间为{times[0]:.2f}—{times[-1]:.2f}秒；先平均预算对应{cmp.pooled_time_s.iloc[0]:.2f}秒（虚线）。",
             fontsize=7.1,color="#46525C")
    fig.text(.045,.084,"右图固定8只、基线未发声、保真门槛0.50及相对海浪5个百分点要求。",
             fontsize=7.1,color="#46525C")
    fig.text(.045,.039,"保留与范围为固定模型的跨域情景点估计；完整预算仅67只，选择差异见岸上证据图。",
             fontsize=7.1,color="#46525C")
    _save(fig,folder,"video_time_transfer")
    _write(per_video,folder,"video_time_distribution")
    _write(cmp.reset_index(),folder,"video_time_aggregation")
    _write(use,folder,"video_time_ranges")


def render(out):
    out=Path(out)
    shore=out/"shore"
    names=("individual_evidence","video_budgets","activity_shifts")
    tables={name:pd.read_csv(shore/(name+".csv")) for name in names}
    tables.update({name:pd.read_csv(out/(name+".csv"))
                   for name in ("video_time_retention","time_method_comparison","shore_boundaries")})
    folder=out/"figures";folder.mkdir(parents=True,exist_ok=True)
    with plt.rc_context(STYLE):
        shore_evidence(tables,folder)
        video_time_transfer(tables,folder)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path(__file__).resolve().parents[1]/"results/q4/shore_integration")
    render(p.parse_args().out)
