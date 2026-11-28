"""Paired sensitivity comparison, conditional on frozen Q4 signal and occurrence curves."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT))
from q4.acoustic import SignalScenario
from q4.boundary import net_probability


def main():
    model = SignalScenario()
    source = ROOT / "results/q4/shore_integration"
    read = lambda path: pd.read_csv(path, float_precision="round_trip")
    video = read(source / "shore/video_budgets.csv").query("complete_budget")
    sea = read(ROOT / "results/q3/derived_events.csv").query("CallType!='control'")
    events = sea.loc[sea.a_flag.eq(1)]
    tracks = sorted(sea.pair_track.unique())
    event_ids = pd.Categorical(events.pair_track, categories=tracks).codes
    times = events.time_approach.to_numpy()
    draws = 5000
    rng = np.random.default_rng(20261128)
    vw = rng.multinomial(len(video), np.ones(len(video))/len(video), size=draws)
    track_w = rng.multinomial(len(tracks), np.ones(len(tracks))/len(tracks), size=draws)
    ew = track_w[:,event_ids]
    valid = ew.sum(axis=1)>0
    vw,ew=vw[valid],ew[valid]
    g,point_g={},{}
    for eta in (.5,1.):
        active=60*(1-eta*video.lost_fraction.to_numpy())
        vote=active[:,None]>=times
        g[eta]=np.sum((vw @ vote)*ew,axis=1)/(len(video)*ew.sum(axis=1))
        point_g[eta]=vote.mean()

    # These two flat/commuting curves were checked in the continuous solver in Q4.
    # Invert the running minimum on a 1-cm grid for draws: only near-connected passes count.
    distances=np.linspace(5,150,14501)
    reference=read(source/"shore_boundaries.csv").query(
        "CallType=='flat' and Context=='commuting' and goal=='recruitment' and tau==.5 and aggregation=='video_mixture'")
    radii,point={},{}
    for name,loss,eta in [("base",.2,1.),("signal_half",.1,1.),("time_half",.2,.5)]:
        advantage=np.minimum.accumulate(net_probability(model,"flat","commuting",distances,loss,0.))
        ref=reference.loc[reference.signal_loss.eq(loss)&reference.eta.eq(eta)].iloc[0]
        def invert(r):
            target=.05/r
            if not np.all((target>=advantage[-1])&(target<=advantage[0])):
                raise ValueError("Bootstrap draw requires explicit support handling.")
            return np.minimum(ref.acoustic_radius_m,np.interp(target,advantage[::-1],distances[::-1]))
        radii[name]=invert(g[eta])
        point[name]=ref.joint_radius_m
        assert abs(invert(point_g[eta])-point[name])<.001
    difference=radii["signal_half"]-radii["time_half"]
    results=dict(target="flat, commuting, 8 birds, zero baseline, tau=.50, 5pp excess, 60s",
        reference="20% relative signal loss, full time transfer",point_radius_m=point,
        point_signal_minus_time_m=point["signal_half"]-point["time_half"],
        draws=draws,valid=int(valid.sum()),seed=20261128,shore_videos=len(video),sea_tracks=len(tracks),
        conditional_difference_percentile_95_m=np.quantile(difference,[.025,.975]).tolist(),
        fraction_resamples_signal_recovers_more=float((difference>0).mean()),
        interpretation="Paired draws reuse the same videos and tracks for both scenarios. Frozen occurrence, M7, criteria and transfer rule. No intervention cost model.")
    (OUT/"roi_probe.json").write_text(json.dumps(results,indent=2)+"\n",encoding="utf-8",newline="\n")
    print(json.dumps(results,ensure_ascii=False))


if __name__=="__main__":
    main()
