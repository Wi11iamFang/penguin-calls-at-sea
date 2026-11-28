"""Render the conditional rebuild with the existing Q3 onset panel layout."""
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .acoustic_outputs import csv_export
from .figures import save
from .onset_figure import CALLS, ENDPOINTS, draw, scenario
from .shared_latency import TGRID, empirical_cdf


def render_shared_time(out, events, observations, curves):
    out = Path(out)
    source = scenario(curves)
    source = source.loc[source.endpoint.isin(ENDPOINTS)].copy()
    if len(source) != len(CALLS) * len(ENDPOINTS) * len(TGRID):
        raise ValueError("The representative scenario does not have all three primary onset curves.")

    panels = {}
    for endpoint in ENDPOINTS:
        flags, times = events[endpoint]
        g = empirical_cdf(flags, times)
        panels[endpoint] = {
            "n": int(flags.sum()),
            "n_control": int(flags[observations.CallType.eq("control")].sum()),
            "n_zero": int(((flags == 1) & (times == 0)).sum()),
            "median": int(TGRID[np.flatnonzero(g >= .5)[0]]),
            "cdf": g,
        }
    folder = out / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"],
        "font.size": 8,
        "axes.unicode_minus": False,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": .65,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }):
        fig = draw(source, panels)
        fig.texts[0].set_text("条件重建模型的首次回应")
        for caption in fig.texts:
            if caption.get_text().startswith("上排为模型预测"):
                caption.set_text("上排为条件重建的点预测。下排合并已回应记录，作为共享时间曲线。")
        save(fig, folder, "shared_time")
    for name in ("shared_time.svg", "shared_time.alignment.json"):
        path = folder / name
        data = path.read_bytes()
        if b"\r\n" in data:
            path.write_bytes(data.replace(b"\r\n", b"\n"))
    csv_export(source.reset_index(drop=True), out / "shared_time_figure_source.csv")
