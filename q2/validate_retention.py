"""Independent raw-data and before/after audit of the retention evidence layer.

The calculation deliberately does not import q2.retention. Existing production
CSV files and fitted parameters are checked against the pre-upgrade snapshot.
"""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate(data_dir, scratch, out=None):
    data_dir,scratch=Path(data_dir),Path(scratch)
    folder=ROOT/'results/q2/retention_upgrade'
    before_path=folder/'before_manifest.json'
    before=json.loads(before_path.read_text(encoding='utf-8'))
    checked=[]
    for entry in before['protected_numeric_files']:
        production=ROOT/entry['path']
        if sha(production)!=entry['sha256']:
            raise AssertionError(f'Production numeric output changed: {entry["path"]}')
        relative=production.relative_to(ROOT/'results/q2/fusion')
        rerun=scratch/relative
        if not rerun.is_file():raise FileNotFoundError(rerun)
        if production.suffix=='.csv':
            pd.testing.assert_frame_equal(pd.read_csv(production),pd.read_csv(rerun),
                check_exact=True,check_dtype=True)
        else:
            a=json.loads(production.read_text(encoding='utf-8'))
            b=json.loads(rerun.read_text(encoding='utf-8'))
            if a!=b:raise AssertionError('Refit fitted parameters differ from production')
        checked.append(entry['path'])

    expected=json.loads((ROOT/'q2/expected_inputs.json').read_text(encoding='utf-8'))
    calls=('flat','modulated','twovoice')
    metrics=('spectrogram','amplitude_spectrum','envelope')
    distances=(4,8,16,32,64,128,256)
    numeric=('observed_mean','valid_comparisons','missing_comparisons',
             'passing_comparisons','observed_passing_share',
             'planned_300_passing_lower','planned_300_passing_upper')
    independent=[];source_hashes={}
    for j,metric in enumerate(metrics):
        for k,call in enumerate(calls):
            source=data_dir/f'Data{3+3*j+k:02d}_correlation1m_{call}_call_{metric}.csv'
            digest=sha(source)
            if digest!=expected[source.name]:raise AssertionError(f'Raw input hash differs: {source.name}')
            source_hashes[source.name]=digest
            raw=pd.read_csv(source)
            if raw.shape!=(300,7) or list(raw.columns)!=[f'{d}m' for d in distances]:
                raise AssertionError('Raw table schema changed')
            for distance in distances:
                values=raw[f'{distance}m'].dropna().to_numpy(float)
                n=len(values);m=300-n
                if n==0 or not np.isfinite(values).all() or np.any(abs(values)>1):
                    raise AssertionError('Raw table has invalid observed coefficients')
                for tau in (.5,.6,.7):
                    h=int(np.count_nonzero(values>=tau));mean=float(np.mean(values))
                    independent.append(dict(call=call,metric=metric,distance_m=distance,
                        threshold=tau,observed_mean=mean,mean_pass=mean>=tau,
                        valid_comparisons=n,missing_comparisons=m,
                        passing_comparisons=h,observed_passing_share=h/n,
                        planned_300_passing_lower=h/300,planned_300_passing_upper=(h+m)/300))
    keys=['call','metric','distance_m','threshold']
    truth=pd.DataFrame(independent).sort_values(keys).reset_index(drop=True)
    new_path=ROOT/'results/q2/fusion/comparison_retention.csv'
    new=pd.read_csv(new_path).sort_values(keys).reset_index(drop=True)
    if len(new)!=189 or new[keys].duplicated().any():raise AssertionError('Incomplete retention table')
    pd.testing.assert_frame_equal(new[keys],truth[keys],check_dtype=False)
    np.testing.assert_allclose(new[list(numeric)],truth[list(numeric)],rtol=0,atol=1e-10)
    np.testing.assert_array_equal(new.mean_pass,truth.mean_pass)
    if set(new.interpretation)!={'comparison_position_share_not_independent_source_or_animal_probability'}:
        raise AssertionError('Retention interpretation marker changed')
    sample=new[(new.call=='flat')&(new.metric=='amplitude_spectrum')&
               (new.distance_m==64)&(new.threshold==.7)].iloc[0]
    if (sample.passing_comparisons,sample.valid_comparisons,sample.missing_comparisons)!=(136,250,50):
        raise AssertionError('Counterexample counts differ')
    np.testing.assert_allclose([sample.observed_passing_share,sample.planned_300_passing_upper],[.544,.62],rtol=0,atol=1e-12)
    for entry in before['original_inputs']:
        if sha(data_dir/entry['name'])!=entry['sha256']:raise AssertionError('Original input changed')
    record=dict(passed=True,protected_numeric_files_unchanged=len(checked),
        scratch_refit_numeric_files_identical=len(checked),
        independent_raw_files=len(source_hashes),retention_rows_independently_recomputed=len(truth),
        raw_input_hashes=source_hashes,retention_table_sha256=sha(new_path),
        before_manifest_sha256=sha(before_path),checker_sha256=sha(__file__),
        validation_scope='raw comparison-position counts and deterministic missing completion bounds; no animal probability or independent-source CI',
        unchanged_prediction_scope='all old numeric CSV outputs and fitted parameters protected byte-for-byte; scratch full refit matches parsed values exactly')
    destination=Path(out) if out is not None else folder/'verification.json'
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8',newline='\n')
    return record


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,required=True)
    parser.add_argument('--scratch',type=Path,required=True)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    print(json.dumps(validate(args.data_dir,args.scratch,args.out),ensure_ascii=False,indent=2))
