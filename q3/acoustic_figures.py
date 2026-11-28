"""Render the acoustic adaptation's onset figure using shared Q3 panel styling."""
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .figures import save
from .onset_figure import CALLS, ENDPOINTS, draw, scenario
from .shared_latency import TGRID, empirical_cdf
from .time_intensity import endpoint


def render_shared_time(out, d, curves):
    out = Path(out)
    data = scenario(curves)
    data = data.loc[data.endpoint.isin(ENDPOINTS)].copy()
    if len(data) != len(CALLS) * len(ENDPOINTS) * len(TGRID):
        raise ValueError("Missing condition in the shared onset figure source.")

    panels = {}
    for name in ENDPOINTS:
        flags, times = endpoint(d, name)
        g = empirical_cdf(flags, times)
        median = int(TGRID[np.flatnonzero(g >= .5)[0]])
        n = int(flags.sum())
        n_zero = int(((flags == 1) & (times == 0)).sum())
        n_control = int(flags[d.CallType.eq("control")].sum())
        panels[name] = dict(n=n, n_control=n_control, n_zero=n_zero, median=median, cdf=g)
        select = data.endpoint.eq(name)
        data.loc[select, "pooled_observed_events"] = n
        data.loc[select, "control_observed_events"] = n_control
        data.loc[select, "pooled_observed_zero_times"] = n_zero
        data.loc[select, "shared_conditional_median_grid_s"] = median

    folder = out / "figures"
    folder.mkdir(parents=True, exist_ok=True)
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
        figure = draw(data, panels)
        figure.texts[0].set_text("声学联合模型下的首次回应")
        for label in figure.texts:
            if label.get_text().startswith("上排为模型预测"):
                label.set_text("上排为声学联合模型点估计。下排合并已回应记录，作为共享时间曲线。")
        save(figure, folder, "shared_time")
    # Use the same bytes the repository preserves under its LF attributes.
    for name in ("shared_time.svg", "shared_time.alignment.json"):
        path = folder / name
        original = path.read_bytes()
        canonical = original.replace(b"\r\n", b"\n")
        if canonical != original:
            path.write_bytes(canonical)
    data.to_csv(out / "shared_time_figure_source.csv", index=False,
                lineterminator="\n", float_format="%.17g")
