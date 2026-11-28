"""Reproduce a source-locked spectrogram/frame figure without repository or skill imports."""
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import argparse
import csv
import gzip
import hashlib
import io
import json
from importlib.metadata import version
import wave

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from PIL import Image
from scipy import signal

OUT = Path(__file__).resolve().parent
NAME = "spectrum_frame_8p9s"
START, STOP, FRAME_TIME = 8.6, 9.4, 8.9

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


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n", encoding="utf-8", newline="\n")


def require_matplotlib_panel_alignment(fig, json_out, tolerance_pt=1.5):
    """Local two-panel alignment gate; no external figure package is required."""
    fig.canvas.draw()
    axes=fig.get_axes()
    if len(axes)!=2:
        raise ValueError("Expected two comparable main panels; the inset color legend is not a data panel.")
    boxes=np.array([[a.get_position().x0,a.get_position().y0,
                     a.get_position().width,a.get_position().height] for a in axes])
    physical=boxes*np.array([fig.get_figwidth()*72,fig.get_figheight()*72]*2)
    checks={"bottom":float(np.ptp(physical[:,1])),"top":float(np.ptp(physical[:,1]+physical[:,3])),
            "width":float(np.ptp(physical[:,2])),"height":float(np.ptp(physical[:,3]))}
    anchors=[]
    for a in axes:
        x,y=a._left_title.get_transform().transform(a._left_title.get_position())
        anchors.append([x/fig.dpi*72-a.get_position().x0*fig.get_figwidth()*72,
                        y/fig.dpi*72-a.get_position().y1*fig.get_figheight()*72])
    checks["title_anchor_x"]=float(np.ptp(np.array(anchors)[:,0]))
    checks["title_anchor_y"]=float(np.ptp(np.array(anchors)[:,1]))
    if any(x>tolerance_pt for x in checks.values()):
        raise ValueError(f"Rendered panel alignment failed: {checks}")
    write_json(json_out,{
        "verdict":"PASS","method":"Self-contained two-panel rendered geometry check",
        "tolerance_pt":tolerance_pt,"figure_inches":list(fig.get_size_inches()),
        "main_panel_boxes_xywh_pt":physical.tolist(),"edge_and_size_differences_pt":checks,
        "inset_scope":"Left-panel color legend excluded from comparable data rectangles"})


def _save(fig, folder, name):
    """Export editable vectors and a preview after the local rendered geometry gate."""
    require_matplotlib_panel_alignment(fig, json_out=folder/(name+".alignment.json"))
    # Preserve the established export order and fixed-size canvas.
    fig.savefig(folder/(name+".pdf"),facecolor="white",metadata={"CreationDate":None,"ModDate":None})
    fig.savefig(folder/(name+".svg"),facecolor="white",metadata={"Date":None})
    fig.savefig(folder/(name+".png"),dpi=300,facecolor="white")
    plt.close(fig)
    fig.savefig(folder/(name+".pdf"),facecolor="white",metadata={"CreationDate":None,"ModDate":None})
    fig.savefig(folder/(name+".svg"),facecolor="white",metadata={"Date":None})
    path=folder/(name+".svg")
    path.write_bytes(path.read_bytes().replace(b"\r\n",b"\n"))


def verify():
    m=json.loads((OUT/"run_manifest.json").read_text(encoding="utf-8"))
    for group in ("inputs_sha256","outputs_sha256"):
        for relative, expected in m[group].items():
            if sha(OUT/relative)!=expected:
                raise ValueError(f"Changed {group}: {relative}")
    print(json.dumps({"verified":True,"matches_reviewed_outputs":m["matches_reviewed_outputs"]},ensure_ascii=False))


def make():
    provenance=json.loads((OUT/"provenance.json").read_text(encoding="utf-8"))
    for relative,info in provenance["inputs"].items():
        if sha(OUT/relative)!=info["sha256"]:
            raise ValueError(f"Source bytes differ: {relative}")
    font_names={f.name for f in font_manager.fontManager.ttflist}
    chosen=next((f for f in STYLE["font.sans-serif"][:-1] if f in font_names),None)
    if chosen is None:
        raise RuntimeError("Install a CJK font: Noto Sans CJK SC, Microsoft YaHei or SimHei, then refresh Matplotlib's font cache.")
    with wave.open(str(OUT/"assets/pcm_context_411776_452224.wav"),"rb") as w:
        if (w.getframerate(),w.getnchannels(),w.getsampwidth(),w.getnframes())!=(48000,2,2,40448):
            raise ValueError("Unexpected PCM format or length")
        raw=w.readframes(w.getnframes())
    info=provenance["inputs"]["assets/pcm_context_411776_452224.wav"]
    if hashlib.sha256(raw).hexdigest()!=info["pcm_bytes_sha256"]:
        raise ValueError("Unexpected sample values")
    fs,channels=48000,2
    x=np.frombuffer(raw,dtype="<i2").reshape(-1,channels).astype(float)/32768
    powers=[]
    for ch in range(channels):
        frequency,times,power=signal.spectrogram(x[:,ch],fs=fs,window="hann",nperseg=1024,
                  noverlap=896,nfft=1024,detrend=False,scaling="density",mode="psd")
        powers.append(power)
    times=times+info["parent_frame_start_inclusive"]/fs
    db=10*np.log10(np.maximum(np.mean(powers,axis=0),1e-16))
    keep=frequency<=3050
    frequency,db=frequency[keep],db[keep]
    if not np.isfinite(db).all() or not np.all(np.diff(times)>0):
        raise ValueError("Invalid spectrogram values")
    with Image.open(OUT/"assets/frame_267_water_roi.png") as im:
        crop=np.array(im.convert("RGB"))
    if crop.shape!=(216,462,3):
        raise ValueError("The registered ROI dimensions changed")
    text=io.StringIO(newline="")
    writer=csv.writer(text,lineterminator="\n")
    writer.writerow(["original_time_s","frequency_hz","channel_mean_psd_db_re_1FS2_per_Hz"])
    for j,t in enumerate(times):
        for i,hz in enumerate(frequency):
            writer.writerow([format(t,".16g"),format(hz,".16g"),format(db[i,j],".16g")])
    csv_bytes=text.getvalue().encode("utf-8")
    csv_hash=hashlib.sha256(csv_bytes).hexdigest()
    # Fixed gzip metadata; uncompressed table has exactly the original CSV layout.
    with (OUT/"spectrogram_source.csv.gz").open("wb") as rawout:
        with gzip.GzipFile(filename="",mode="wb",fileobj=rawout,mtime=0) as zipped:
            zipped.write(csv_bytes)

    with plt.rc_context(STYLE | {"font.size": 7.8, "svg.hashsalt": NAME}):
        fig, axes = plt.subplots(1, 2, figsize=(7.09, 3.5))
        panel_width = .40
        panel_height = panel_width*7.09*(216/462)/3.5
        for ax,left in zip(axes,(.075,.56)):
            ax.set_position([left,.34,panel_width,panel_height])
        a,b = axes
        fig.text(.045,.947,"8.9秒的声谱与水面画面",fontsize=12,fontweight="bold",color="#183442")
        fig.text(.045,.89,"同一原视频时间轴 · 弱谐波候选，声源待定",fontsize=8.1,color="#46525C")
        mesh = a.pcolormesh(times,frequency/1000,db,cmap="magma",shading="auto",
                            vmin=-120,vmax=-30,rasterized=True)
        a.axvline(FRAME_TIME,color="white",ls=(0,(3,2)),lw=.8)
        a.set_xlim(START,STOP);a.set_ylim(0,3)
        a.set_xticks([8.6,8.7,8.8,8.9,9.0,9.1,9.2,9.3,9.4])
        a.set_yticks([0,1,2,3])
        a.set_xlabel("原视频时间（秒）");a.set_ylabel("频率（kHz）")
        a.set_title("a  同源PCM声谱",loc="left",fontsize=9.1,fontweight="bold",pad=9)
        # Inset legend is not a comparable data panel; main plot areas remain equal.
        cax=a.inset_axes([0,-.40,.40,.04])
        cb=fig.colorbar(mesh,cax=cax,orientation="horizontal",ticks=[-120,-75,-30])
        cb.ax.tick_params(labelsize=7.1,length=2,pad=1.5)
        cb.outline.set_linewidth(.4)
        fig.text(.27,.184,"PSD（dB re 1 FS²/Hz）",fontsize=7.1,color="#46525C")
        b.imshow(crop,interpolation="nearest",aspect="equal")
        b.set_xticks([]);b.set_yticks([])
        for sp in b.spines.values():sp.set_visible(False)
        b.set_title("b  8.900秒水面裁区",loc="left",fontsize=9.1,fontweight="bold",pad=9)
        fig.text(.56,.275,"原帧267（30 fps，零基帧号）",fontsize=7.3,color="#46525C")
        fig.text(.56,.23,"ROI：x 710–1172，y 432–648 px",fontsize=7.1,color="#46525C")
        fig.text(.045,.105,"虚线对应右帧时刻；本图不判定声源或发声个体，物理声画偏移未独立校准。",
                 fontsize=7.1,color="#46525C")
        fig.text(.045,.054,"来源：Thiebault et al. (2026), Supplementary 2 · CC BY 4.0",fontsize=7.1,color="#46525C")
        fig.text(.045,.014,"doi:10.5281/zenodo.21376649 · 既定水面裁区，无定位箭头、锐化或图像补全",fontsize=7.1,color="#46525C")
        _save(fig,OUT,NAME)

    reviewed=provenance["reviewed_original"]
    names=[NAME+ext for ext in (".png",".pdf",".svg",".alignment.json")]+["spectrogram_source.csv.gz"]
    inputs=["reproduce.py","provenance.json","requirements.txt",*provenance["inputs"]]
    report={"version":"vocal-attribution-figure-run-v1",
        "inputs_sha256":{p:sha(OUT/p) for p in inputs},
        "outputs_sha256":{p:sha(OUT/p) for p in names},
        "uncompressed_spectrum_csv_sha256":csv_hash,
        "matches_reviewed_outputs":{**{k:sha(OUT/(NAME+"."+k))==reviewed[k+"_sha256"] for k in ("png","pdf","svg")},
                                    "spectrum_csv":csv_hash==reviewed["spectrum_csv_sha256"]},
        "python_version":sys.version.split()[0],
        "packages":{p:version(p) for p in ("numpy","scipy","matplotlib","Pillow")},
        "available_preferred_font":chosen,"main_panel_alignment":"PASS",
        "qa_scope":"Archived PDF audits apply to the reviewed PDF bytes; different fonts or library versions need fresh visual QA"}
    write_json(OUT/"run_manifest.json",report)
    print(json.dumps({"rendered":True,"matches_reviewed_outputs":report["matches_reviewed_outputs"]},ensure_ascii=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true",help="Verify saved inputs and outputs without redrawing")
    args=parser.parse_args()
    verify() if args.verify else make()
