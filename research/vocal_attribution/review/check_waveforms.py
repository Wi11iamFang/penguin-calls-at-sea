"""Compare the three original example WAVs to the decoded Supplementary 2 audio."""
from pathlib import Path
from hashlib import sha256
import argparse
import json
import wave
import numpy as np
import pandas as pd
from scipy import signal

HERE = Path(__file__).resolve().parent

def compare(directory, pcm):
    manifest=json.loads((HERE/"review_manifest.json").read_text(encoding="utf-8"))
    assert sha256(next(directory.glob("Supplementary2*.mp4")).read_bytes()).hexdigest()==manifest["upstream_source_sha256"]
    assert sha256(pcm.read_bytes()).hexdigest()==manifest["decoded_wav_sha256"]
    def decode(path):
        with wave.open(str(path)) as w:
            assert w.getsampwidth()==2
            return w.getframerate(),np.frombuffer(w.readframes(w.getnframes()),dtype="<i2").reshape(-1,w.getnchannels()).astype(float)
    fs,video=decode(pcm)
    assert fs==48000
    band=signal.butter(4,[180,2400],fs=12000,btype="bandpass",output="sos")
    x=signal.sosfiltfilt(band,signal.resample_poly(video,1,4,axis=0),axis=0)
    windows={"flat":(.2708321,.7893333),"modulated":(.2699203,.7770004),"two-voice":(0.,1.)}
    rows=[]
    for file in sorted(directory.glob("*.wav")):
        label=file.stem.rsplit("_",1)[-1]; a,b=windows[label]
        fs,y=decode(file); assert fs==12000 and y.shape[1]==1
        s=signal.sosfiltfilt(band,y[:,0])[round(a*fs):round(b*fs)]
        s=s-s.mean()
        for ch,arm in enumerate(x.T):
            n=len(s); cs=np.r_[0,np.cumsum(arm)]; ss=np.r_[0,np.cumsum(arm**2)]
            energy=(ss[n:]-ss[:-n]-(cs[n:]-cs[:-n])**2/n).clip(min=1)
            corr=np.abs(signal.correlate(arm,s,"valid",method="fft"))/(np.linalg.norm(s)*np.sqrt(energy))
            i=int(np.argmax(corr))
            rows.append(dict(example=label,template_start_s=a,template_end_s=b,channel=ch+1,
                             peak_abs_normalized_correlation=corr[i],peak_start_s=i/fs))

    return pd.DataFrame(rows)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,required=True)
    parser.add_argument("--pcm",type=Path,required=True)
    args=parser.parse_args()
    computed=compare(args.data_dir,args.pcm)
    saved=pd.read_csv(HERE/"waveform_screen.csv")
    pd.testing.assert_frame_equal(computed,saved,rtol=1e-9,atol=1e-10)
    print("Six fixed template/channel comparisons match the archive.")
