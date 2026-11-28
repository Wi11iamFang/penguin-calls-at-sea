"""Rebuild the final blinded panels or verify the historical model inputs and time key."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import wave

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import signal


HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def verify():
    manifest = record("review_manifest.json")
    for relative, expected in manifest["archived_sha256"].items():
        if digest(HERE / relative) != expected:
            raise ValueError(f"Archived evidence changed: {relative}")
    key = record("window_key.json")
    for name, expected in key["blind_input_sha256"].items():
        if digest(HERE / "blind_inputs" / name) != expected:
            raise ValueError(f"Anonymous panel differs from the review input: {name}")
    with (HERE / "decoded_intervals.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))[1:]
    observations = record("astra_audio.json")["observations"]
    if set(observations) != set(key["sound_start_s"]) or {r[0] for r in rows} != set(observations):
        raise ValueError("Missing audio window")
    for code, start, _, label, lo, hi, *_ in rows:
        decision, interval, *_ = observations[code]
        assert label == decision and float(start) == key["sound_start_s"][code]
        if interval is None:
            assert lo == hi == ""
        else:
            np.testing.assert_allclose(np.array(interval) + float(start), [float(lo), float(hi)], atol=5e-6, rtol=0)
    print(f"Verified {len(manifest['archived_sha256'])} evidence files, 17 blinded panels and five decoded times.")


def visual(frame_directory, out, key, font_file):
    spans = key["visual_start_s"]
    frames = {}
    for start in spans.values():
        for i in range(21):
            number = round(start*30) + 3*i
            path = frame_directory / f"f{number:06d}.png"
            if not path.is_file():
                matches = list(frame_directory.glob(f"frame_{number:06d}_pts_*_t_*.png"))
                if len(matches) != 1:
                    raise FileNotFoundError(f"Expected one full 1920x1080 source frame for index {number}")
                path = matches[0]
            frames[number] = path
    font = ImageFont.truetype(str(font_file), 20)
    for code, start in spans.items():
        for page in range(3):
            context = Image.new("RGB", (1280, 4*262), (30,30,30))
            detail = Image.new("RGB", (1280, 4*287), (30,30,30))
            for tile_index in range(7):
                step = 7*page + tile_index
                with Image.open(frames[round(start*30)+3*step]) as im:
                    assert im.size == (1920,1080)
                    wide = im.crop((0,365,1920,690)).resize((640,108), Image.Resampling.LANCZOS)
                    small = im.crop((680,402,1320,657))
                    for canvas, tile, height in ((context,wide,262),(detail,small,287)):
                        x,y = (tile_index%2)*640, (tile_index//2)*height
                        ImageDraw.Draw(canvas).text((x+4,y+1), f"{code}  +{step/10:.1f} s", fill="white", font=font)
                        canvas.paste(tile, (x,y+29))
            context.save(out / f"{code}{page+1}w.png")
            detail.save(out / f"{code}{page+1}r.png")


def sound(pcm_file, out, key):
    with wave.open(str(pcm_file)) as wav:
        assert (wav.getframerate(),wav.getnchannels(),wav.getsampwidth()) == (48000,2,2)
        pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").reshape(-1,2).astype(float)/32768
    for code,start in key["sound_start_s"].items():
        first, n, pad = round(start*48000), 38400, 1024
        sub = pcm[first-pad:first+n+pad]
        f,t,p = signal.spectrogram(sub.T, fs=48000, window="hann", nperseg=1024,
                                   noverlap=896, detrend=False, scaling="density", mode="psd")
        db = 10*np.log10(np.maximum(p.mean(axis=0), 1e-16))
        fig,ax = plt.subplots(3,1,figsize=(9,6.2),sharex=True,height_ratios=[1,1.5,2.3],layout="constrained")
        blocks = pcm[first:first+n,0].reshape(-1,24)
        ax[0].fill_between(np.arange(len(blocks))*24/48000,blocks.min(1),blocks.max(1),lw=0,color="#28487a")
        ax[0].set(ylim=(-1,1),ylabel="L amplitude",title=f"{code}   /   local time")
        for panel,upper in zip(ax[1:],[12000,3000]):
            keep=f<=upper
            mesh=panel.pcolormesh(t-pad/48000,f[keep]/1000,db[keep],shading="auto",cmap="magma",vmin=-120,vmax=-30)
            panel.set(ylabel="kHz",ylim=(0,upper/1000))
        ax[-1].set(xlim=(0,.8),xlabel="Clip-relative seconds")
        fig.colorbar(mesh,ax=ax.tolist(),label="Mean stereo PSD (dB FS²/Hz)")
        fig.savefig(out/f"{code}.png",dpi=130)
        plt.close(fig)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--movie",type=Path)
    parser.add_argument("--frames-dir",type=Path,help="Source PNGs, zero-based frame indices")
    parser.add_argument("--pcm",type=Path)
    parser.add_argument("--out",type=Path,help="New directory for optional reconstructed panels")
    parser.add_argument("--font",type=Path,help="Font for the neutral panel IDs (original: Consolas)")
    args=parser.parse_args()
    verify()
    if any((args.movie,args.frames_dir,args.pcm,args.out)):
        if not all((args.movie,args.frames_dir,args.pcm,args.out)):
            parser.error("Panel reconstruction requires --movie, --frames-dir, --pcm and --out.")
        manifest=record("review_manifest.json")
        if digest(args.movie)!=manifest["upstream_source_sha256"] or digest(args.pcm)!=manifest["decoded_wav_sha256"]:
            raise ValueError("Review requires the registered MP4 and PCM.")
        args.out.mkdir(parents=True, exist_ok=False)
        key=record("window_key.json")
        visual(args.frames_dir,args.out,key,args.font or font_manager.findfont("DejaVu Sans Mono"))
        sound(args.pcm,args.out,key)
