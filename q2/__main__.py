"""Run: python -m q2 --data-dir PATH [--out results/q2]."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
import importlib.metadata
import numpy as np
import pandas as pd
from .models import METHODS, fit, continuous_range

DIST = np.array([4, 8, 16, 32, 64, 128, 256], float)
CALLS = ['flat', 'modulated', 'twovoice']
METRICS = ['spectrogram', 'amplitude_spectrum', 'envelope']
THRESHOLDS = np.round(np.arange(.40, .901, .01), 2)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_data(root):
    rows, manifest = [], []
    expected_path = Path(__file__).with_name('expected_inputs.json')
    if not expected_path.is_file():
        raise FileNotFoundError('Q2 expected_inputs.json hash lock is required')
    expected = json.loads(expected_path.read_text())
    for mi, metric in enumerate(METRICS):
        for ci, call in enumerate(CALLS):
            number = 3+mi*3+ci
            filename = f'Data{number:02d}_correlation1m_{call}_call_{metric}.csv'
            path = root/filename
            digest = sha(path)
            if expected.get(filename) != digest:
                raise ValueError(f'Input SHA256 mismatch: {filename}')
            raw = pd.read_csv(path)
            if list(raw.columns) != [f'{int(d)}m' for d in DIST] or raw.shape != (300, 7):
                raise ValueError(f'Unexpected input schema: {filename}, {raw.shape}')
            a = raw.apply(pd.to_numeric, errors='raise').to_numpy()
            if np.isinf(a).any() or np.nanmin(a) < -1 or np.nanmax(a) > 1:
                raise ValueError(f'Invalid correlation: {filename}')
            manifest.append(dict(file=filename, sha256=digest, rows=300,
                                 valid_values=int(np.isfinite(a).sum())))
            for j, d in enumerate(DIST):
                v = a[:, j]; v = v[np.isfinite(v)]
                n, missing = len(v), 300-len(v)
                mean = float(v.mean())
                rows.append(dict(file=filename, call=call, metric=metric, distance_m=d,
                    n_pairs=n, missing=missing, mean=mean, median=float(np.median(v)),
                    sd=float(v.std(ddof=1)), q25=float(np.quantile(v, .25)),
                    q75=float(np.quantile(v, .75)), minimum=float(v.min()), maximum=float(v.max()),
                    missing_zero=float(v.sum()/300),
                    missing_shift=float((v.sum()+missing*np.clip(mean-.1, -1, 1))/300),
                    missing_low=float((v.sum()-missing)/300),
                    missing_high=float((v.sum()+missing)/300)))
    return pd.DataFrame(rows), manifest


def scores(frame, group):
    result = []
    for keys, sub in frame.groupby(group, sort=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        valid = sub[np.isfinite(sub.prediction)]
        e = valid.prediction-valid.observed
        result.append(dict(zip(group, keys), n_expected=len(sub), n_scored=len(valid),
                           mae=float(e.abs().mean()), rmse=float(np.sqrt((e*e).mean())),
                           bias=float(e.mean()), failures=int((sub.status=='failed').sum()),
                           unsupported=int((sub.status=='unsupported').sum()),
                           outside_legal=int(((valid.prediction < -1)|(valid.prediction > 1)).sum())))
    return pd.DataFrame(result)


def cross_validate(summary, target='mean', coordinate='distance', selected=None, edf=3.):
    rows = []
    for method in selected or METHODS:
        for d in DIST:
            for (call, metric), s in summary.groupby(['call', 'metric']):
                s = s.sort_values('distance_m'); train = s[s.distance_m != d]
                status, error, pred = 'ok', '', np.nan
                try:
                    curve = fit(method, train.distance_m, train[target], edf, coordinate)
                    pred = float(curve([d])[0])
                    if not np.isfinite(pred): status = 'unsupported'
                except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
                    status, error = 'failed', str(exc)
                observed = float(s.loc[s.distance_m == d, target].iloc[0])
                rows.append(dict(method=method, call=call, metric=metric, distance_m=d,
                    split='interior' if d in DIST[1:-1] else 'boundary',
                    train_distances=','.join(str(int(v)) for v in train.distance_m),
                    observed=observed, prediction=pred, status=status, error=error,
                    target=target, coordinate=coordinate, nominal_edf=edf))
    return pd.DataFrame(rows)


def evaluate_scenario(summary, method, scenario, target='mean', dropped=None,
                      edf=3., coordinate='distance', include_weights=False):
    s = summary if dropped is None else summary[summary.distance_m != dropped]
    lo, hi = float(s.distance_m.min()), float(s.distance_m.max())
    curves, params, diagnostics, prediction_rows = {}, [], [], []
    for (call, metric), g in s.groupby(['call', 'metric']):
        g = g.sort_values('distance_m')
        try:
            curve = fit(method, g.distance_m, g[target], edf, coordinate)
        except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
            diagnostics.append(dict(method=method, scenario=scenario, call=call,
                                    metric=metric, status='failed', error=str(exc)))
            continue
        curves[call, metric] = curve
        grid = np.unique(np.r_[np.linspace(lo, hi, 4097), curve.x])
        vals = curve(grid)
        residual = curve(g.distance_m)-g[target].to_numpy()
        diagnostics.append(dict(method=method, scenario=scenario, call=call, metric=metric,
            status='ok', min_prediction=float(vals.min()), max_prediction=float(vals.max()),
            outside_legal=bool(((vals < -1-1e-9)|(vals > 1+1e-9)).any()),
            increasing_segments=int((np.diff(vals)>1e-9).sum()),
            residual_bias=float(residual.mean()), residual_max_abs=float(abs(residual).max())))
        if scenario == 'baseline':
            params.append(dict(method=method, call=call, metric=metric, params=curve.params,
                               knots_x=curve.x.tolist(), knots_y=curve.y.tolist()))
            for d, observed, r in zip(g.distance_m, g[target], residual):
                prediction_rows.append(dict(method=method, call=call, metric=metric,
                    distance_m=d, observed=observed, prediction=observed+r, residual=r))
    ranges, dense = [], []
    weights = [('equal', np.ones(3)/3)]
    if include_weights:
        weights += [(f'w_{i}_{j}_{4-i-j}', np.array([i,j,4-i-j])/4)
                    for i in range(5) for j in range(5-i)]
    for call in CALLS:
        if not all((call, metric) in curves for metric in METRICS): continue
        grid = np.unique(np.r_[np.linspace(lo, hi, 4097),
                              *[curves[call, metric].x for metric in METRICS]])
        Y = np.array([curves[call, metric](grid) for metric in METRICS])
        if scenario == 'baseline':
            # Compact exported grid, preserving exact knots and all measured distances.
            gd = np.unique(np.r_[np.linspace(lo, hi, 505), DIST,
                                *[curves[call, metric].x for metric in METRICS]])
            yd = np.array([curves[call, metric](gd) for metric in METRICS])
            for j, d in enumerate(gd):
                dense.append(dict(method=method, call=call, distance_m=d,
                    **{m: yd[i,j] for i,m in enumerate(METRICS)},
                    equal_mean=yd[:,j].mean(), all_min=yd[:,j].min()))
        for weight_name, w in weights:
            rules = [('mean', w@Y)]
            if weight_name == 'equal':
                rules += [('all', Y.min(axis=0))]
                if scenario == 'baseline': rules += list(zip(METRICS, Y))
            for rule, y in rules:
                for t in THRESHOLDS:
                    ranges.append(dict(method=method, scenario=scenario, call=call,
                        rule=rule, weight=weight_name, threshold=t,
                        support_min_m=lo, support_max_m=hi,
                        **continuous_range(grid, y, t)))
    return ranges, diagnostics, params, prediction_rows, dense


def save_csv(out, name, rows):
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    df.to_csv(out/name, index=False, encoding='utf-8-sig', float_format='%.10g')
    return df


def legacy_main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument('--data-dir', type=Path, required=True)
    ap.add_argument('--out', type=Path, default=Path('results/q2'))
    args = ap.parse_args(); out = args.out; out.mkdir(parents=True, exist_ok=True)
    summary, inputs = load_data(args.data_dir)
    save_csv(out, 'distance_summary.csv', summary)
    oof = cross_validate(summary)
    save_csv(out, 'validation_predictions.csv', oof)
    inner = oof[oof.split=='interior']
    score = scores(inner, ['method']).sort_values(['mae','method'])
    # Never allow a failed candidate to rank on a favourable subset.
    score.loc[score.n_scored != score.n_expected, ['mae','rmse']] = np.nan
    score = score.sort_values(['mae','method'], na_position='last')
    score.insert(0, 'rank', range(1,len(score)+1))
    save_csv(out, 'validation_scores.csv', score)
    save_csv(out, 'validation_by_metric.csv', scores(inner, ['method','metric']))
    save_csv(out, 'validation_by_call.csv', scores(inner, ['method','call']))
    save_csv(out, 'validation_by_curve.csv', scores(inner, ['method','call','metric']))
    save_csv(out, 'validation_by_distance.csv', scores(inner, ['method','distance_m']))
    save_csv(out, 'boundary_diagnostics.csv', scores(oof[oof.split=='boundary'], ['method','distance_m']))
    top2 = score.loc[score.n_scored==45, 'method'].head(2).tolist()
    rankings = []
    for d in DIST[1:-1]:
        sc = scores(inner[inner.distance_m != d], ['method']).sort_values('mae')
        sc['rank'] = range(1,len(sc)+1); sc['omitted_test_distance'] = d
        rankings.append(sc)
    save_csv(out, 'score_rank_sensitivity.csv', pd.concat(rankings))
    settings = []
    for target, coord, methods, edf, name in [
        ('median','distance',list(METHODS),3.,'median'),
        ('mean','log2',['M0','M5','M6'],3.,'log2'),
        ('mean','distance',['M3','M4'],2.5,'edf2.5'),
        ('mean','distance',['M3','M4'],3.5,'edf3.5')]:
        cv = cross_validate(summary, target, coord, methods, edf)
        sc = scores(cv[cv.split=='interior'], ['method']); sc['scenario'] = name
        settings.append(sc)
        save_csv(out, f'validation_{name}_predictions.csv', cv)
    save_csv(out, 'setting_validation_scores.csv', pd.concat(settings))
    all_ranges, all_diag, all_params, residuals, dense = [], [], [], [], []
    for method in METHODS:
        scenarios = [('baseline', {}), ('median', {'target':'median'})]
        scenarios += [(f'drop_{int(d)}m', {'dropped':d}) for d in DIST]
        scenarios += [(t, {'target':t}) for t in ['missing_zero','missing_shift','missing_low','missing_high']]
        if method in top2 and method in ('M0','M5','M6'):
            scenarios.append(('log2', {'coordinate':'log2'}))
        if method in top2 and method in ('M3','M4'):
            scenarios += [('edf2.5',{'edf':2.5}), ('edf3.5',{'edf':3.5})]
        for scenario, kw in scenarios:
            r, diag, p, res, dn = evaluate_scenario(summary, method, scenario,
                                   include_weights=scenario=='baseline', **kw)
            all_ranges += r; all_diag += diag; all_params += p; residuals += res; dense += dn
        print(f'{method} complete', flush=True)
    ranges = save_csv(out, 'threshold_ranges.csv', all_ranges)
    save_csv(out, 'fit_diagnostics.csv', all_diag)
    save_csv(out, 'training_residuals.csv', residuals)
    save_csv(out, 'fitted_curves.csv', dense)
    save_csv(out, 'example_ranges.csv', ranges[(ranges.scenario=='baseline') &
        (ranges.weight=='equal') & ranges.threshold.isin([.5,.6,.7])])
    # In-window robustness: never pool a shortened support window with the 4–256 m result.
    stable = ranges[(ranges.weight=='equal') & (ranges.rule.isin(['mean','all'])) &
        ranges.scenario.isin(['baseline','median',*[f'drop_{int(d)}m' for d in DIST[1:-1]]])]
    stability = []
    for keys, sub in stable.groupby(['method','call','rule','threshold']):
        base = sub[sub.scenario=='baseline'].iloc[0]
        cross = sub[sub.status=='crossing']
        stability.append(dict(zip(['method','call','rule','threshold'], keys),
            scenarios=len(sub), crossings=len(cross), below_near=int((sub.status=='below_near').sum()),
            right_censored=int((sub.status=='right_censored').sum()), baseline_radius_m=base.radius_m,
            baseline_status=base.status, min_crossing_m=cross.radius_m.min(),
            max_crossing_m=cross.radius_m.max(), crossing_span_m=cross.radius_m.max()-cross.radius_m.min()))
    save_csv(out, 'threshold_stability.csv', stability)
    rankrows = []
    for keys, sub in ranges[ranges.rule.isin(['mean','all'])].groupby(
            ['method','scenario','rule','weight','threshold']):
        if len(sub) != 3: continue
        ordered = sub.assign(rank_value=sub.radius_m.fillna(-np.inf)).sort_values(
            ['rank_value','call'], ascending=[False,True])
        # Explicit ties/boundaries; order alone is not a claimed strict ranking.
        rankrows.append(dict(zip(['method','scenario','rule','weight','threshold'], keys),
            descending_order='>'.join(ordered.call), statuses='|'.join(ordered.status),
            strict_identified=bool((ordered.status=='crossing').all() and
                                  np.all(np.abs(np.diff(ordered.radius_m))>1e-6))))
    save_csv(out, 'call_order_sensitivity.csv', rankrows)
    (out/'fitted_parameters.json').write_text(json.dumps(all_params, indent=2), encoding='utf-8')
    manifest = dict(python=platform.python_version(), packages={p:importlib.metadata.version(p)
        for p in ['numpy','pandas','scipy','matplotlib']}, inputs=inputs,
        sources={p.name:sha(p) for p in sorted(Path(__file__).parent.glob('*.py'))},
        protocol_sha256=sha(Path(__file__).with_name('PROTOCOL.md')),
        main_folds=DIST[1:-1].tolist(), boundary_folds=[4,256],
        top_two_for_deep_review=top2, threshold_resolution_m=252/4096,
        source_calls_per_call_type=3, independent_recording_ids_available=False)
    (out/'run_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(score.to_string(index=False), flush=True)
    print('Top two for review:', top2, flush=True)


def main():
    import sys
    if '--legacy' in sys.argv:
        sys.argv.remove('--legacy')
        legacy_main()
    else:
        from .fusion import main as fusion_main
        fusion_main()


if __name__ == '__main__':main()
