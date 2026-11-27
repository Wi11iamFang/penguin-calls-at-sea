"""Fail-closed verification of complete frozen Q1 runs, including under python -O."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import SplineTransformer, StandardScaler

from q1.data import CLASSES, FEATURES, SOURCE_SHA256, load_data
from . import artifacts

MODELS = ("A_common", "A_order", "A_detuning", "A_harmonic", "A_full", "A_additive",
          "B_flags", "B_common_flags", "B_common_flags_values")
VALIDATIONS = ("date_holdout", "year_forward")
RULES = ("ordinary", "balanced")
C_VALUES = (.1, 1., 10.)
PROB = ["p_" + c for c in CLASSES]
PRIOR = ["train_prior_" + c for c in CLASSES]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, message, *, atol=1e-9, rtol=1e-9, equal_nan=False):
    a, b = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    require(a.shape == b.shape, f"{message}: shape {a.shape} != {b.shape}")
    require(bool(np.allclose(a, b, atol=atol, rtol=rtol, equal_nan=equal_nan)), message)


def table(bundle, name, columns):
    frame = pd.read_csv(bundle / name)
    require(set(columns).issubset(frame.columns), f"{name}: missing required columns")
    return frame


def exact_keys(frame, columns, expected, name):
    require(not frame[columns].isna().any().any(), f"{name}: missing key")
    require(not frame.duplicated(columns).any(), f"{name}: duplicate key")
    found = set(frame[columns].itertuples(index=False, name=None))
    require(found == set(expected), f"{name}: incomplete/unexpected key set; expected {len(expected)}, found {len(found)}")


def row_ids(value):
    try:
        ids = json.loads(value)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("Invalid JSON row list") from exc
    require(isinstance(ids, list) and all(type(x) is int for x in ids), "Audit row IDs must be integers")
    require(len(ids) == len(set(ids)), "Duplicated audit row IDs")
    return ids


def coordinates(source):
    duration, f0, peak, q25, q50, q75 = source[list(FEATURES)].to_numpy(float).T
    ratio = peak/f0
    return np.column_stack((np.log(duration), np.log(f0), np.log(ratio), np.log(q50/f0),
                            np.log(q75/q25), (q50-q25)/np.maximum(q75-q25, 1.), abs(ratio-np.rint(ratio))))


def split_contract(source, dates):
    ids = source.index.to_numpy()
    splits = {("date_holdout", day): (ids[dates.to_numpy() != day], ids[dates.to_numpy() == day])
              for day in sorted(dates.unique())}
    splits[("year_forward", "2022")] = (ids[dates.str.startswith("2021-")], ids[dates.str.startswith("2022-")])
    return splits


def prior_for(source, ids):
    counts = source.loc[ids, "CallType"].value_counts().reindex(CLASSES, fill_value=0).to_numpy()
    require((counts > 0).all(), "Training fold is missing a class")
    return counts / counts.sum()


def verify_fits(source, dates, splits, bundle):
    tuning = table(bundle, "additive_tuning.csv", ["validation", "held", "C", "inner_log_loss", "n_inner_predictions"])
    tuning["held"] = tuning.held.astype(str)
    exact_keys(tuning, ["validation", "held", "C"], [(v,h,c) for v,h in splits for c in C_VALUES], "additive tuning")
    require(np.isfinite(tuning.inner_log_loss).all() and (tuning.inner_log_loss >= 0).all(), "Invalid tuning loss")
    chosen = {}
    for (v,h), (train, _) in splits.items():
        rows = tuning[(tuning.validation == v) & (tuning.held == h)]
        require((rows.n_inner_predictions == len(train)).all(), "Incomplete inner predictions")
        chosen[(v,h)] = min(zip(rows.inner_log_loss, rows.C))[1]
    expected = {}
    for (v,h), (train,test) in splits.items():
        for model in MODELS:
            c = chosen[(v,h)] if model == "A_additive" else None
            expected[(v,h,model,"outer_fit",c,None)] = (train,test)
        y = pd.Categorical(source.loc[train,"CallType"], categories=CLASSES).codes
        for c in C_VALUES:
            for number,(sub,val) in enumerate(GroupKFold(4).split(train,y,dates.loc[train].to_numpy()),1):
                expected[(v,h,"A_additive","inner_tuning",c,number)] = (train[sub],train[val])
    audits = table(bundle,"fitting_audit.csv",["validation","held","model","stage","C","inner_fold",
        "n_train","n_test","train_row_ids","test_row_ids","train_dates","test_dates",*PRIOR,
        "median_F02","median_PulseRate","imputation_scope"])
    found = set()
    for row in audits.itertuples():
        key = (row.validation,str(row.held),row.model,row.stage,
               None if pd.isna(row.C) else float(row.C),None if pd.isna(row.inner_fold) else float(row.inner_fold))
        require(key in expected and key not in found,f"Unexpected/duplicate fit audit key: {key}")
        found.add(key); etrain,etest = expected[key]
        train,test = row_ids(row.train_row_ids),row_ids(row.test_row_ids)
        require(set(train)==set(etrain) and set(test)==set(etest),f"Fit rows differ from frozen split: {key}")
        require(row.n_train==len(train) and row.n_test==len(test),"Fit cardinality differs")
        require(not set(train)&set(test) and not set(dates.loc[train])&set(dates.loc[test]),"Fit rows/dates overlap")
        require(json.loads(row.train_dates)==sorted(set(dates.loc[train])),"Training dates differ from source")
        require(json.loads(row.test_dates)==sorted(set(dates.loc[test])),"Test dates differ from source")
        close([getattr(row,n) for n in PRIOR],prior_for(source,train),"Audit prior mismatch",atol=1e-11)
        if row.model=="B_common_flags_values":
            close([row.median_F02,row.median_PulseRate],source.loc[train,["F02","PulseRate"]].median().to_numpy(),"Imputation is not training-only")
            require(row.imputation_scope=="outer_training_observed_raw_values","Wrong imputation scope")
        else:
            require(pd.isna(row.median_F02) and pd.isna(row.median_PulseRate) and row.imputation_scope=="none","Unexpected imputation")
    require(found==set(expected),f"Missing fit audits: expected {len(expected)}, found {len(found)}")
    folds = table(bundle,"folds.csv",["validation","held","role","row_id","date","actual"])
    folds["held"] = folds.held.astype(str)
    expected_folds = {(v,h,role,int(i),dates.loc[i],source.loc[i,"CallType"])
        for (v,h),(tr,te) in splits.items() for role,ids in [("train",tr),("test",te)] for i in ids}
    exact_keys(folds,["validation","held","role","row_id","date","actual"],expected_folds,"fold inventory")
    verify_preprocessing(source,splits,chosen,bundle)
    return len(expected)


def verify_preprocessing(source,splits,chosen,bundle):
    """Reconstruct only training preprocessing; never refit a classifier."""
    knots=table(bundle,"additive_knots.csv",["validation","held","C","spline_knots","training_log_ratio_min","training_log_ratio_max"])
    knots["held"]=knots.held.astype(str)
    exact_keys(knots,["validation","held"],set(splits),"outer spline knots")
    coefs=table(bundle,"additive_coefficients.csv",["validation","held","C","call","basis","coefficient","basis_mean","basis_scale"])
    coefs["held"]=coefs.held.astype(str)
    require(np.isfinite(coefs[["coefficient","basis_mean","basis_scale"]].to_numpy()).all() and (coefs.basis_scale>0).all(),"Invalid additive coefficient metadata")
    x=pd.DataFrame(coordinates(source),index=source.index); expected=set()
    for (v,h),(tr,_) in splits.items():
        xt=x.loc[tr].to_numpy()
        spline=SplineTransformer(n_knots=3,degree=2,include_bias=False,extrapolation="linear")
        basis=spline.fit_transform(xt[:,[2]])
        scaler=StandardScaler().fit(np.column_stack([basis,xt[:,[0,1,3,4,5,6]]]))
        names=["ratio__"+n for n in spline.get_feature_names_out(["log_peak_over_f01"])]+[
            "linear__"+n for n in ["log_duration","log_f01","log_q50_over_f01","log_q75_over_q25","quartile_position","integer_harmonic_deviation"]]
        item=knots[(knots.validation==v)&(knots.held==h)].iloc[0]
        require(item.C==chosen[(v,h)],"Spline C differs from selected tuning result")
        close(json.loads(item.spline_knots),spline.bsplines_[0].t,"Spline knots are not outer-training knots")
        close([item.training_log_ratio_min,item.training_log_ratio_max],[xt[:,2].min(),xt[:,2].max()],"Spline training range mismatch")
        for call in CLASSES:
            rows=coefs[(coefs.validation==v)&(coefs.held==h)&(coefs.call==call)]
            require(set(rows.basis)==set(["intercept",*names]) and (rows.C==chosen[(v,h)]).all(),"Incomplete/mismatched additive coefficients")
            for name,mean,scale in zip(["intercept",*names],[0.,*scaler.mean_],[1.,*scaler.scale_]):
                expected.add((v,h,call,name)); selected=rows[rows.basis==name]
                require(len(selected)==1,"Duplicate coefficient")
                close(selected[["basis_mean","basis_scale"]].iloc[0].to_numpy(),[mean,scale],"Scaling is not outer-training scaling")
    exact_keys(coefs,["validation","held","call","basis"],expected,"additive coefficients")


def verify_probabilities(source,dates,splits,bundle):
    predictions=table(bundle,"predictions.csv",["validation","task","model","rule","held","row_id","date","actual","predicted",*PROB,*PRIOR])
    scores=table(bundle,"scores.csv",["validation","task","model","rule","n","accuracy","balanced_accuracy","macro_f1","log_loss","brier","flat_recall","mod_recall","tv_recall","tv_precision","tv_hits","tv_predicted","date_accuracy","date_balanced_accuracy","date_log_loss"])
    expected=set(product(VALIDATIONS,MODELS,RULES))
    require(not predictions.duplicated(["validation","model","rule","row_id"]).any(),"Duplicate prediction row")
    found=set(predictions[["validation","model","rule"]].itertuples(index=False,name=None))
    require(found==expected,f"Prediction group inventory mismatch: expected 36, found {len(found)}")
    exact_keys(scores,["validation","model","rule"],expected,"scores")
    require((predictions.task==predictions.model.str[0]).all() and (scores.task==scores.model.str[0]).all(),"Task identity differs from model registry")
    checks=[]
    for (validation,model,rule),block in predictions.groupby(["validation","model","rule"]):
        ids=set(source.index if validation=="date_holdout" else splits[("year_forward","2022")][1])
        require(set(block.row_id)==ids and len(block)==len(ids),"Incomplete held-out row inventory")
        require(list(block.actual)==list(source.loc[block.row_id,"CallType"]),"Prediction labels differ from source")
        require(list(block.date)==list(dates.loc[block.row_id]),"Prediction dates differ from source")
        held=block.date.to_numpy() if validation=="date_holdout" else np.full(len(block),"2022")
        require(np.array_equal(block.held.astype(str).to_numpy(),held),"Held fold differs from source")
        probability=block[PROB].to_numpy(float)
        require(np.isfinite(probability).all() and (probability>=0).all() and (probability<=1).all(),"Invalid probabilities")
        close(probability.sum(1),np.ones(len(block)),"Probability rows do not sum to one")
        y=pd.Categorical(block.actual,categories=CLASSES).codes
        pred=pd.Categorical(block.predicted,categories=CLASSES).codes
        require((pred>=0).all(),"Unknown predicted label")
        for h,rows in block.groupby("held"):
            train,_=splits[(validation,str(h))];prior=prior_for(source,train)
            close(rows[PRIOR].to_numpy(),np.tile(prior,(len(rows),1)),"Prediction prior is not training-only",atol=1e-11)
            p=rows[PROB].to_numpy();decision=(p/prior if rule=="balanced" else p).argmax(1)
            require(np.array_equal(decision,pd.Categorical(rows.predicted,categories=CLASSES).codes),"Prediction disagrees with registered decision rule")
        count=np.zeros((3,3),int);np.add.at(count,(y,pred),1)
        hits=np.diag(count);recall=hits/count.sum(1);f1=2*hits/(count.sum(0)+count.sum(1))
        losses=-np.log(np.clip(probability[np.arange(len(y)),y],1e-15,1.))
        weights=1./block.groupby("date").date.transform("size").to_numpy();correct=pred==y
        values={"n":len(block),"accuracy":correct.mean(),"balanced_accuracy":recall.mean(),
            "macro_f1":f1.mean(),"log_loss":losses.mean(),"brier":np.square(probability-np.eye(3)[y]).sum(1).mean(),
            "flat_recall":recall[0],"mod_recall":recall[1],"tv_recall":recall[2],"tv_hits":hits[2],
            "tv_predicted":count[:,2].sum(),"tv_precision":hits[2]/count[:,2].sum() if count[:,2].sum() else np.nan,
            "date_accuracy":np.average(correct,weights=weights),"date_log_loss":np.average(losses,weights=weights),
            "date_balanced_accuracy":np.mean([np.average(correct[y==k],weights=weights[y==k]) for k in range(3)])}
        reference=scores[(scores.validation==validation)&(scores.model==model)&(scores.rule==rule)].iloc[0]
        for metric,value in values.items():
            close(np.asarray(value),np.asarray(reference[metric]),f"Score mismatch: {validation}/{model}/{rule}/{metric}",equal_nan=True)
        checks.append({"validation":validation,"model":model,"rule":rule,"n":len(block),"metrics_recomputed":list(values)})
    for _,block in predictions.groupby(["validation","model"]):
        a=block[block.rule=="ordinary"].sort_values("row_id");b=block[block.rule=="balanced"].sort_values("row_id")
        close(a[PROB].to_numpy(),b[PROB].to_numpy(),"Decision rule changed probabilities",atol=0,rtol=0)
    return predictions,checks


def verify_calibration(predictions,bundle):
    cal=table(bundle,"calibration.csv",["validation","task","model","probability_type","call","bin_low","bin_high","n","mean_probability","observed_fraction"])
    require(np.isfinite(cal[["bin_low","bin_high"]].to_numpy()).all(),"Invalid calibration edges")
    bins=np.rint(cal.bin_low.to_numpy()*5).astype(int)
    close(cal.bin_low.to_numpy(),bins/5,"Unexpected calibration lower edges")
    close(cal.bin_high.to_numpy(),(bins+1)/5,"Unexpected calibration upper edges")
    cal=cal.assign(bin=bins)
    exact_keys(cal,["validation","model","call","bin"],set(product(VALIDATIONS,MODELS,CLASSES,range(5))),"calibration")
    require((cal.probability_type=="unadjusted").all() and (cal.task==cal.model.str[0]).all(),"Wrong calibration identity")
    for (v,m),rows in predictions[predictions.rule=="ordinary"].groupby(["validation","model"]):
        p=rows[PROB].to_numpy();y=pd.Categorical(rows.actual,categories=CLASSES).codes
        for k,call in enumerate(CLASSES):
            for b,low in enumerate(np.arange(0.,1.,.2)):
                high=low+.2; selected=(p[:,k]>=low)&((p[:,k]<=high) if b==4 else (p[:,k]<high))
                item=cal[(cal.validation==v)&(cal.model==m)&(cal.call==call)&(cal.bin==b)].iloc[0]
                expected=[int(selected.sum()),p[selected,k].mean() if selected.any() else np.nan,(y[selected]==k).mean() if selected.any() else np.nan]
                close(item[["n","mean_probability","observed_fraction"]].to_numpy(),expected,"Calibration arithmetic mismatch",equal_nan=True)


def verify_core(data,bundle,manifest):
    require(manifest.get("input_sha256")==SOURCE_SHA256 and manifest.get("expected_input_sha256")==SOURCE_SHA256,"Wrong manifest input identity")
    require(len(data)==108 and data.row_id.tolist()==list(range(1,109)),"Unexpected source row identities")
    require(data.CallType.value_counts().to_dict()=={"flat":44,"mod":40,"tv":24},"Unexpected source labels")
    require(manifest.get("recordings")==108 and manifest.get("dates")==16,"Wrong manifest data counts")
    source=data.set_index("row_id");dates=pd.to_datetime(source.Date,format="%d/%m/%Y").dt.strftime("%Y-%m-%d")
    require(dates.nunique()==16 and set(dates.str[:4])=={"2021","2022"},"Unexpected source dates")
    splits=split_contract(source,dates)
    require(len(splits)==17 and len(splits[("year_forward","2022")][0])==27,"Unexpected split contract")
    audit_checks=verify_fits(source,dates,splits,bundle)
    predictions,checks=verify_probabilities(source,dates,splits,bundle)
    verify_calibration(predictions,bundle)
    pairs=table(bundle,"beat_pairs.csv",["row_id","date","call","F01","F02","delta_f","PulseRate","beat_error","beat_ratio"])
    require(len(pairs)==24 and not pairs.row_id.duplicated().any() and set(pairs.row_id)==set(source.index[source.CallType=="tv"]),"Incomplete beat records")
    require((pairs.call=="tv").all() and list(pairs.date)==list(dates.loc[pairs.row_id]),"Beat row identity mismatch")
    truth=source.loc[pairs.row_id]
    close(pairs[["F01","F02","PulseRate"]].to_numpy(),truth[["F01","F02","PulseRate"]].to_numpy(),"Beat measurements changed",equal_nan=True)
    delta=abs(truth.F02.to_numpy()-truth.F01.to_numpy())
    close(pairs.delta_f.to_numpy(),delta,"Beat difference mismatch")
    close(pairs.beat_error.to_numpy(),truth.PulseRate.to_numpy()-delta,"Beat residual mismatch",equal_nan=True)
    ratio=np.divide(truth.PulseRate.to_numpy(),delta,out=np.full(len(delta),np.nan),where=delta>0)
    close(pairs.beat_ratio.to_numpy(),ratio,"Beat ratio mismatch",equal_nan=True)
    require(pairs.PulseRate.isna().sum()==4,"Missing pulse rates were filled")
    audio=json.loads((bundle/"audio_readiness.json").read_text(encoding="utf-8"))
    require(audio.get("task")=="C_raw_audio_recognition" and audio.get("status")=="not_evaluable","Wrong audio task status")
    require(audio.get("accuracy") is None and audio.get("classifier_or_llm_listening_run") is False and audio.get("record_level_audio_mapping_available") is False,"Unsupported audio performance claim")
    require(isinstance(audio.get("files"),list) and audio.get("examples_found")==len(audio["files"]),"Audio inventory count mismatch")
    summary=json.loads((bundle/"models_summary.json").read_text(encoding="utf-8"))
    require(set(summary.get("models",[]))==set(MODELS) and summary.get("prediction_rows")==3402 and summary.get("score_rows")==36 and summary.get("outer_splits")==17,"Model summary inventory mismatch")
    for name in ["models_summary.json","beat_summary.json"]:
        item=json.loads((bundle/name).read_text(encoding="utf-8"))
        require(item.get("bootstrap_draws")==manifest.get("bootstrap_draws"),f"Mixed run settings: {name}")
    return {"passed":True,"run_id":manifest["run_id"],"prediction_groups":len(checks),"checks":checks,
        "probability_rule_separation":True,"all_expected_test_rows":True,"no_beat_imputation":True,
        "no_audio_accuracy_claim":True,"training_boundary_records_checked":audit_checks,
        "training_only_medians_and_priors":True,"complete_fit_and_prediction_contract":True,
        "source_task_date_bindings":True,"outer_additive_preprocessing_recomputed":True,
        "scope":"Sealed run integrity, full split inventory, source identities, preprocessing and independent score arithmetic."}


def verify(data,out,*,staging=False,write=True):
    bundle=artifacts.resolve_bundle(Path(out))
    try:
        manifest=artifacts.validate_manifest(bundle,allowed_statuses=("validating",) if staging else ("completed",))
        result=verify_core(data,bundle,manifest)
        if write:
            artifacts.write_verification(bundle,result)
        return result
    except Exception as exc:
        if write:
            artifacts.invalidate_verification(bundle,exc)
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--out",type=Path,default=Path("results/q1/research"))
    args=parser.parse_args();result=verify(load_data(args.data),args.out)
    print(f"Verified run {result['run_id']}: {result['prediction_groups']} held-out prediction groups.")


if __name__=="__main__":
    main()
