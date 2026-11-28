"""Independent recomputation of functional experiment artifacts.

No fitting or input mutation. Verifies scores, nested membership and selection,
training preprocessing, frozen cues, paired cluster intervals, and file hashes.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

ROOT=Path(__file__).resolve().parents[2]
CALLS=("flat","mod","tv")
METRICS=("spectrogram","amplitude_spectrum","envelope")
METHODS=("base","distance_quad","mean_equal","geometric_equal","softmin_equal","hard_min",
         "selected_compensation","selected_weights")
CANDIDATES=("base","distance_quad","mean_equal","geometric_equal","softmin_equal","hard_min",
            "mean_spectral","geometric_spectral","softmin_spectral",
            "mean_temporal","geometric_temporal","softmin_temporal")
COMPENSATION=CANDIDATES[2:6]
WEIGHTS={"equal":np.ones(3)/3,"spectral":np.array([.4,.4,.2]),"temporal":np.array([.25,.25,.5])}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def close(a,b,tolerance=2e-10):
    np.testing.assert_allclose(a,b,rtol=0,atol=tolerance,equal_nan=True)


def design(d):
    natural=d.Type.eq("call").to_numpy()
    logd=np.log(d.Distance.to_numpy()/50.)
    return np.column_stack([*[(d.CallType==c).astype(float) for c in CALLS],
        *[(d.Context==c).astype(float) for c in ("searching","after")],
        *[natural*(d.Context==c).astype(float) for c in ("searching","after")],
        logd,*[(d.CallType==c).astype(float)*logd for c in CALLS],
        np.log(d.Npenguins.to_numpy()/8.),np.log1p(d.VocalNcallsBefore.to_numpy())])


def loss(y,p,metric):
    if metric=="brier":return (p-y)**2
    p=np.clip(p,1e-15,1-1e-15)
    return -y*np.log(p)-(1-y)*np.log1p(-p)


def raw_cues(d,parameters):
    result=np.zeros((len(d),3))
    for call,alias in zip(CALLS,("flat","modulated","twovoice")):
        mask=d.CallType.eq(call).to_numpy()
        distances=d.Distance.to_numpy()[mask]
        assert np.all((distances>=4)&(distances<=256))
        for j,metric in enumerate(METRICS):
            matches=[x for x in parameters if x["model_id"]=="M7" and x["call"]==alias and x["metric"]==metric]
            assert len(matches)==1
            r=matches[0];p=r["params"]
            assert r["x"][0]==4 and r["x"][-1]==256
            result[mask,j]=p["a"]/(1+np.exp(p["power"]*(np.log(distances)-p["log_midpoint"])))
    return result


def integrate(d,cues,candidate):
    if candidate=="base":return None
    natural=d.Type.eq("call").to_numpy();result=np.zeros(len(d))
    if candidate=="distance_quad":result[natural]=np.log(d.loc[natural,"Distance"].to_numpy()/50.)**2;return result
    if candidate=="hard_min":result[natural]=cues[natural].min(1);return result
    rule,weight=candidate.split("_");w=WEIGHTS[weight];parts=cues[natural]
    if rule=="mean":z=parts@w
    elif rule=="geometric":z=np.exp(np.log(parts)@w)
    elif rule=="softmin":z=(parts**-2@w)**(-.5)
    else:raise AssertionError(candidate)
    result[natural]=z
    return result


def verify_preprocessing(d,cues,oof,selections,records):
    assert len(records)==40
    seen=set()
    for r in records:
        key=(r["outer_fold"],r["method"]);assert key not in seen;seen.add(key)
        test=oof.outer_fold.eq(r["outer_fold"]).to_numpy();train=~test
        a=d.loc[train];b=d.loc[test];xa=design(a);xb=design(b)
        chosen=selections[(selections.outer_fold==r["outer_fold"])&(selections.method==r["method"])].iloc[0]
        assert r["candidate"]==chosen.candidate and r["C"]==chosen.C
        raw=integrate(d,cues,r["candidate"])
        if raw is not None:
            residual=np.zeros(len(d))
            for call in CALLS:
                fit=train & d.CallType.eq(call).to_numpy()
                use=d.CallType.eq(call).to_numpy()
                matrix=np.column_stack([np.ones(fit.sum()),np.log(d.loc[fit,"Distance"].to_numpy()/50.)])
                coefficients=np.linalg.lstsq(matrix,raw[fit],rcond=None)[0]
                close(coefficients,r["residualizer"][call],1e-9)
                residual[use]=raw[use]-coefficients[0]-coefficients[1]*np.log(d.loc[use,"Distance"].to_numpy()/50.)
            residual[np.abs(residual)<1e-12]=0.
            assert np.all(residual[d.Type.eq("control")]==0.)
            xa=np.column_stack([xa,residual[train]]);xb=np.column_stack([xb,residual[test]])
        else:assert r["residualizer"] is None
        mean=xa.mean(0);scale=xa.std(0);scale[scale==0]=1.
        close(mean,r["scaler_mean"],1e-9);close(scale,r["scaler_scale"],1e-9)
        predicted=expit(((xb-np.asarray(r["scaler_mean"]))/np.asarray(r["scaler_scale"]))@np.asarray(r["model_coefficients"])+r["intercept"])
        close(predicted,oof.loc[test,"p_"+r["method"]].to_numpy())
    return len(records)


def verify_run(out,d,cues,label,manifest):
    folder=out/label;group="expID" if label=="pair" else "pair_track"
    oof=pd.read_csv(folder/"oof.csv").sort_values("source_row_1based").reset_index(drop=True)
    assert len(oof)==278 and oof.source_row_1based.nunique()==278
    assert set(oof.source_row_1based)==set(d.source_row_1based)
    for name in ("expID","pair_track","Type","CallType","Context","Distance","Npenguins","VocalNcallsBefore","observed"):
        np.testing.assert_array_equal(oof[name],d[name])
    prob=oof[["p_"+m for m in METHODS]].to_numpy();assert np.isfinite(prob).all() and np.all((prob>=0)&(prob<=1))
    outer=pd.read_csv(folder/"outer_folds.csv").sort_values("source_row_1based")
    np.testing.assert_array_equal(outer.source_row_1based,d.source_row_1based)
    np.testing.assert_array_equal(outer.outer_fold,oof.outer_fold)
    assert set(outer.outer_fold)==set(range(1,6))
    inner=pd.read_csv(folder/"inner_folds.csv")
    tuning=pd.read_csv(folder/"inner_scores.csv")
    selections=pd.read_csv(folder/"selections.csv")
    assert len(tuning)==180 and len(selections)==40
    expected_settings={(n,float(c)) for n in CANDIDATES for c in (.1,1.,10.)}
    for fold in range(1,6):
        test=oof.outer_fold.eq(fold);train=~test
        assert not set(oof.loc[train,group])&set(oof.loc[test,group])
        assert not set(oof.loc[train,"expID"])&set(oof.loc[test,"expID"])
        members=inner[inner.outer_fold==fold]
        assert members.source_row_1based.nunique()==len(members)==int(train.sum())
        assert set(members.source_row_1based)==set(oof.loc[train,"source_row_1based"])
        assert set(members.inner_fold)=={1,2,3,4}
        mapping=oof.set_index("source_row_1based")
        np.testing.assert_array_equal(members.expID,members.source_row_1based.map(mapping.expID))
        np.testing.assert_array_equal(members.pair_track.astype(str),members.source_row_1based.map(mapping.pair_track).astype(str))
        assert members.groupby(group).inner_fold.nunique().eq(1).all()
        table=tuning[tuning.outer_fold==fold].copy()
        assert len(table)==36 and set(zip(table.candidate,table.C))==expected_settings
        assert np.array_equal(table.candidate_order.to_numpy(),table.candidate.map({n:i for i,n in enumerate(CANDIDATES)}).to_numpy())
        assert table.n_inner_scored.eq(int(train.sum())).all()
        assert table.n_inner_groups.eq(oof.loc[train,group].nunique()).all()
        assert np.isfinite(table[["inner_brier","inner_log_loss"]]).all().all()
        assert table.inner_brier.between(0,1).all()
        for method in METHODS:
            selected=selections[(selections.outer_fold==fold)&(selections.method==method)]
            assert len(selected)==1;selected=selected.iloc[0]
            allowed=COMPENSATION if method=="selected_compensation" else (CANDIDATES[2:] if method=="selected_weights" else (method,))
            eligible=table[table.candidate.isin(allowed)].copy()
            eligible["brier_tie"]=eligible.inner_brier.round(12)
            best=eligible.sort_values(["brier_tie","candidate_order","C"]).iloc[0]
            assert selected.candidate==best.candidate and selected.C==best.C,(label,fold,method)
            close(selected.inner_brier,best.inner_brier)
            assert selected.n_train==int(train.sum()) and selected.n_test==int(test.sum())
    scores=pd.read_csv(folder/"scores.csv");calibration=pd.read_csv(folder/"calibration.csv")
    assert len(scores)==24 and len(calibration)==120
    for subset in ("all","natural","control"):
        block=oof if subset=="all" else oof[oof.Type.eq("call" if subset=="natural" else "control")]
        y=block.observed.to_numpy()
        for method in METHODS:
            p=block["p_"+method].to_numpy();r=scores[(scores.subset==subset)&(scores.method==method)].iloc[0]
            assert r.n==len(block) and r.events==y.sum()
            close(r.brier,loss(y,p,"brier").mean());close(r.log_loss,loss(y,p,"log_loss").mean())
            close(r.mean_prediction,p.mean());close(r.calibration_bias,p.mean()-y.mean())
            bins=np.minimum((p*5).astype(int),4)
            c=calibration[(calibration.subset==subset)&(calibration.method==method)]
            assert c.n.sum()==len(block)
            for bucket in range(5):
                row=c[c.bin==bucket].iloc[0];take=bins==bucket
                assert row.n==take.sum()
                close(row.mean_prediction,p[take].mean() if take.any() else np.nan)
                close(row.observed_rate,y[take].mean() if take.any() else np.nan)
    comparisons=pd.read_csv(folder/"paired_differences.csv")
    assert len(comparisons)==36
    rng=np.random.default_rng(manifest["bootstrap_seed_"+label]);draws=manifest["bootstrap_draws"]
    for subset in ("all","natural","control"):
        block=oof if subset=="all" else oof[oof.Type.eq("call" if subset=="natural" else "control")]
        groups=sorted(block[group].astype(str).unique());weights=rng.multinomial(len(groups),np.ones(len(groups))/len(groups),size=draws)
        counts=block.groupby(block[group].astype(str)).size().reindex(groups).to_numpy()
        denominator=weights@counts;y=block.observed.to_numpy()
        for row in comparisons[comparisons.subset==subset].itertuples(index=False):
            p=block["p_"+row.method].to_numpy();q=block["p_"+row.reference].to_numpy()
            differences=loss(y,p,row.metric)-loss(y,q,row.metric)
            sums=pd.Series(differences,index=block.index).groupby(block[group].astype(str)).sum().reindex(groups).to_numpy()
            sampled=(weights@sums)/denominator;lower,upper=np.quantile(sampled,[.025,.975])
            close(row.difference,differences.mean());close(row.lower,lower);close(row.upper,upper)
            assert row.n==len(block) and row.groups==len(groups) and row.draws==draws
    records=json.loads((folder/"outer_preprocessing.json").read_text(encoding="utf-8"))
    n_preprocess=verify_preprocessing(d,cues,oof,selections,records)
    # Explicitly post hoc: this diagnostic is not an eligible selected model,
    # never changes the adoption gate, and uses only outer-training Type rates.
    reference=oof[["source_row_1based","expID","Type","observed","outer_fold"]].copy()
    reference["p_type_rate"]=np.nan
    for fold in range(1,6):
        train=reference.outer_fold.ne(fold);test=~train
        rate=reference.loc[train].groupby("Type")["observed"].mean()
        reference.loc[test,"p_type_rate"]=reference.loc[test,"Type"].map(rate)
    assert reference.p_type_rate.notna().all()
    ref_scores=[]
    for subset in ("all","natural","control"):
        block=reference if subset=="all" else reference[reference.Type.eq("call" if subset=="natural" else "control")]
        ref_scores.append({"validation":label,"subset":subset,"n":len(block),
            "brier":float(np.mean((block.p_type_rate-block.observed)**2)),
            "reference":"outer_training_type_event_rate", "posthoc":True,
            "used_for_selection_or_gate":False})
    validation_dir=out/"validation";validation_dir.mkdir(exist_ok=True)
    reference.to_csv(validation_dir/(label+"_posthoc_type_rate_oof.csv"),index=False,float_format="%.12g",lineterminator="\n")
    pd.DataFrame(ref_scores).to_csv(validation_dir/(label+"_posthoc_type_rate_scores.csv"),index=False,float_format="%.12g",lineterminator="\n")
    return {"validation":label,"rows":len(oof),"methods":len(METHODS),"outer_folds":5,
            "inner_settings_checked":len(tuning),"selections_checked":len(selections),
            "preprocessing_records_checked":n_preprocess,"scores_recomputed":len(scores),
            "paired_intervals_recomputed":len(comparisons),"passed":True}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/"results/q2/functional")
    args=parser.parse_args();out=args.out
    manifest=json.loads((out/"manifest.json").read_text(encoding="utf-8"))
    inputs={"behavior_inputs":Path(__file__).with_name("data")/"behavior_inputs.csv",
            "source_manifest":Path(__file__).with_name("data")/"source.json",
            "frozen_curve_parameters":ROOT/"results/q2/fusion/fitted_parameters.json",
            "protocol":Path(__file__).with_name("FUNCTIONAL_PROTOCOL.md")}
    for name,path in inputs.items():assert digest(path)==manifest["input_hashes"][name],name
    for name,sha in manifest["code_hashes"].items():assert digest(ROOT/name)==sha,name
    for name,sha in manifest["output_sha256"].items():assert digest(out/name)==sha,name
    d=pd.read_csv(inputs["behavior_inputs"]).sort_values("source_row_1based").reset_index(drop=True)
    d["observed"]=(d.VocalNcalls>d.VocalNcallsBefore).astype(int)
    tracks=d[d.Type.eq("call")].set_index("expID").PlaybackTrack
    d["pair_track"]=d.expID.map(tracks).astype(str)
    assert len(d)==278 and d.expID.nunique()==139 and d.observed.sum()==81 and d.pair_track.nunique()==28
    close(d.observed,d.VocalYesNo)
    cues=raw_cues(d,json.loads(inputs["frozen_curve_parameters"].read_text(encoding="utf-8")))
    saved=pd.read_csv(out/"frozen_cue_values.csv").sort_values("source_row_1based")
    close(cues,saved[["M7_"+m for m in METRICS]].to_numpy())
    for candidate in CANDIDATES[1:]:close(integrate(d,cues,candidate),saved[candidate].to_numpy())
    validations=[]
    for label in ("pair","track"):
        if manifest["validation"] in ("both",label):validations.append(verify_run(out,d,cues,label,manifest))
    result={"passed":True,"input_and_code_hashes_verified":True,"frozen_cues_independently_recomputed":True,
            "validation_runs":validations,"checker_sha256":digest(__file__),
            "scope":"recomputed from stored nested OOF and train-preprocessing records; not full model refitting"}
    (out/"validation.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8",newline="\n")
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":main()
