"""Reproduce a fixed vocal-attribution sensitivity audit, without model fitting.

python -m research.vocal_attribution.audit_model
python -m research.vocal_attribution.audit_model --verify [--data0 ORIGINAL_DATA02]

Only this package's results are written. README and media evidence are not locked.
"""
from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
import itertools
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from q3.conditional_followup import read_verified_events
from q3.acoustic_adaptation import publish_file
from q4.acoustic import SignalScenario
from q4.boundary import net_probability, net_threshold_roots
from q2.research.decision_audit import continuous_range

VERSION = 'vocal-attribution-fixed-predictions-v1'
RESULTS = PACKAGE / 'results'
Q3 = ROOT / 'results/q3'
Q4 = ROOT / 'results/q4/shore_integration'
CALLS = ('flat', 'mod', 'tv')
VR = [f'VR{i}' for i in range(1, 20)]
PROBS = [f'p_{i:03b}' for i in range(8)]
CANDIDATE_LINES = [25, 58, 72, 79, 87, 108, 136, 152, 166, 194, 214, 227, 239]
BISECTION_STEPS = 18
KAPPA = .05
CSV_NAMES = ('record_screen.csv', 'candidate_records.csv', 'paired_bounds.csv',
             'q3_fixed_oof_comparison.csv', 'q3_label_assignments.csv',
             'q3_candidate_contributions.csv', 'q4_tipping_point.csv',
             'q4_continuous_margin.csv')


def require(ok, message):
    if not bool(ok):
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n',
                    encoding='utf-8', newline='\n')


def save(path, frame):
    frame.to_csv(path, index=False, encoding='utf-8-sig', float_format='%.12g', lineterminator='\n')


def verified_input_locks():
    """Retain published input locks, rather than blessing arbitrary current tables."""
    rebuild_path = Q3 / 'conditional_rebuild/run_manifest.json'
    rebuild = read_json(rebuild_path)
    q4_manifest_path = Q4 / 'run_manifest.json'
    q4_manifest = read_json(q4_manifest_path)
    gate_manifest_path = Q3 / 'conditional_gate_trial/run_manifest.json'
    gate_manifest = read_json(gate_manifest_path)
    locks = dict(rebuild['input_sha256'])
    locks['results/q3/conditional_rebuild/eight_state_oof.csv'] = rebuild['output_sha256']['eight_state_oof.csv']
    for name in ('joint_oof.csv', 'joint_model.json', 'q4_conditional_probabilities.csv', 'gate_selection.json'):
        locks['results/q3/conditional_gate_trial/' + name] = gate_manifest['output_sha256'][name]
    for name in ('functions.csv', 'boundaries.csv'):
        locks['results/q4/shore_integration/' + name] = q4_manifest['output_sha256'][name]
    for relative in ('q4/acoustic.py', 'q4/boundary.py', 'q4/source.py'):
        require(sha(ROOT / relative) == q4_manifest['code_sha256'][relative],
                f'Consumed Q4 implementation differs from the published run: {relative}')
    for path in (rebuild_path, q4_manifest_path, gate_manifest_path,
                 Q3 / 'audit_summary.json', ROOT / 'q3/source_migrations.json'):
        locks[path.relative_to(ROOT).as_posix()] = sha(path)
    for relative, expected in locks.items():
        path = (ROOT / relative).resolve()
        require(path.is_relative_to(ROOT), 'Input lock must stay inside the repository')
        require(sha(path) == expected, f'Published input changed: {relative}')
    require(q4_manifest['data02_sha256'] == rebuild['data_sha256'] == gate_manifest['input_sha256'],
            'Q3 and Q4 do not refer to the same original Data02 bytes')
    return locks


def validate_events(d):
    require(len(d) == 278 and d.expID.nunique() == 139, 'Expected 278 rows in 139 experiment pairs')
    require(np.array_equal(d.row_id, np.arange(278)), 'row_id is not the original row order')
    require(np.array_equal(d.csv_line, np.arange(2, 280)), 'csv_line is not the original CSV line number')
    require(d.csv_line.is_unique and not d.duplicated(['expID', 'Type']).any(), 'Duplicate row/pair identity')
    require(d.groupby('expID').Type.agg(lambda x: set(x) == {'call', 'control'}).all(),
            'Every expID must contain one natural and one control recording')
    require(set(d.CallType) == {*CALLS, 'control'}, 'Unexpected CallType coding')
    require(d.Type.eq('control').equals(d.CallType.eq('control')), 'Type/CallType disagreement')
    natural = d.loc[d.Type.eq('call')].set_index('expID', verify_integrity=True)
    control = d.loc[d.Type.eq('control')].set_index('expID', verify_integrity=True).loc[natural.index]
    for field in ('Context', 'Date'):
        require(natural[field].equals(control[field]), f'Paired {field} differs')
    for field, raw in (('h', d.HeadsUpYesNo.eq(1)), ('v_any', d.VocalNcalls.gt(0)),
                       ('a_flag', d.ApproachYesNo.eq(1)), ('v_original', d.VocalYesNo.eq(1)),
                       ('a_time', d.ApproachLatency.notna())):
        require(np.array_equal(d[field], raw.astype(int)), f'Formal endpoint mismatch: {field}')
    require(tuple(d[['h', 'v_any', 'a_flag', 'v_original', 'a_time']].sum()) == (68, 85, 23, 81, 28),
            'Official 68/85/23 events or alternate-definition audit counts changed')
    require(np.array_equal(d.state_main, 4 * d.h + 2 * d.v_any + d.a_flag), 'Eight-state coding mismatch')
    require(d.pair_track.equals(d.expID.map(natural.PlaybackTrack)), 'Natural track-to-pair mapping differs')
    require(d.pair_calltype.equals(d.expID.map(natural.CallType)), 'Natural call type-to-pair mapping differs')
    require(d.pair_track.nunique() == 28, 'Expected 28 natural playback tracks')
    # These changes are retained, not silently matched away.
    require(natural.Distance.ne(control.Distance).sum() == 90, 'Paired distance audit changed')
    require(natural.Npenguins.ne(control.Npenguins).sum() == 2, 'Paired group-size audit changed')
    require(set(d[VR].stack()) <= {*CALLS, 'modflat'}, 'Unknown response type; do not guess its meaning')
    require(d.VocalNcalls.ge(0).all() and d.VocalNcalls.eq(d.VocalNcalls.astype(int)).all(),
            'Post-playback call counts must be nonnegative integers')
    count = d[VR].notna().sum(axis=1)
    require(count.gt(0).equals(d.v_any.eq(1)), 'VR presence and formal vocal occurrence disagree')


def load_events(data0=None):
    d, raw_hash = read_verified_events()
    validate_events(d)
    if data0 is not None:
        require(sha(data0) == raw_hash, '--data0 is not the registered original Data02 file')
        raw = pd.read_csv(data0, keep_default_na=False, na_values=['', 'NA'])
        expected_columns = list(d.columns[2:list(d.columns).index('h')])
        require(list(raw.columns) == expected_columns, 'Original Data02 column order differs')
        pd.testing.assert_frame_equal(raw, d[expected_columns], check_dtype=False)
    return d, raw_hash


def screening(d):
    natural = d.Type.eq('call')
    different = (d[VR].isin(CALLS) & d[VR].ne(d.CallType, axis=0)).any(axis=1)
    candidate = natural & d.v_any.eq(1) & ~different
    require(d.loc[candidate, 'csv_line'].tolist() == CANDIDATE_LINES,
            'The fixed single-mechanism audit requires the original 13 candidate rows')
    require(int((natural & different).sum()) == 65, 'Different-type natural occurrence count changed')
    screen = d[['row_id', 'csv_line', 'expID', 'CallType', 'Context', 'Distance', 'Npenguins',
                'VocalNcalls', 'h', 'v_any', 'a_flag', 'state_main', *VR]].copy()
    screen['vr_code_count'] = d[VR].notna().sum(axis=1)
    screen['vr_count_matches_calls'] = screen.vr_code_count.eq(d.VocalNcalls)
    screen['has_modflat'] = d[VR].eq('modflat').any(axis=1)
    # The playback-copy screen has a stimulus call type only in the natural arm.
    screen['has_definite_different_type'] = different.where(natural).astype('boolean')
    screen['copy_ambiguity_candidate'] = candidate
    # A candidate is a hypothetical admissible recoding, never a detected annotation error.
    screen['alternative_state'] = d.state_main - 2 * candidate.astype(int)
    original = d.state_main.to_numpy()
    alternative = screen.alternative_state.to_numpy()
    require(np.array_equal(original // 4, alternative // 4)
            and np.array_equal(original % 2, alternative % 2), 'A V-only recoding changed H or A')
    columns = ['csv_line', 'expID', 'CallType', 'Context', 'Distance', 'Npenguins', 'state_main', *VR]
    cases = d.loc[candidate, columns].rename(columns={'state_main': 'state'}).copy()
    cases['alternative_state'] = cases.state - 2
    natural_rows = d.loc[natural].set_index('expID', verify_integrity=True)
    control_rows = d.loc[~natural].set_index('expID', verify_integrity=True).loc[natural_rows.index]
    other = pd.Series(different.loc[natural].to_numpy(), index=natural_rows.index)
    groups = [('all', np.ones(len(natural_rows), bool)),
              ('same_distance', natural_rows.Distance.eq(control_rows.Distance)),
              *[(call, natural_rows.CallType.eq(call)) for call in CALLS]]
    bounds = []
    for group, mask in groups:
        n = int(np.sum(mask))
        high = int(natural_rows.loc[mask, 'v_any'].sum())
        low = int(other[mask].sum())
        ctrl = int(control_rows.loc[mask, 'v_any'].sum())
        bounds.append(dict(group=group, n_pairs=n, recorded_natural_vocal=high,
                           different_type_natural_vocal=low, control_vocal=ctrl,
                           lower_excess=(low - ctrl) / n, upper_excess=(high - ctrl) / n))
    return candidate, screen, cases, pd.DataFrame(bounds)


def align_oof(frame, d, name):
    require(len(frame) == 278 and frame.csv_line.is_unique and set(frame.csv_line) == set(d.csv_line),
            f'{name}: OOF coverage differs')
    aligned = frame.set_index('csv_line', verify_integrity=True).loc[d.csv_line]
    for field in ('expID', 'CallType', 'Context'):
        require(np.array_equal(aligned[field], d[field]), f'{name}: {field} row mismatch')
    require(np.array_equal(aligned.state, d.state_main), f'{name}: official labels differ')
    p = aligned[PROBS].to_numpy(float)
    require(np.isfinite(p).all() and (p > 0).all() and (p < 1).all(), f'{name}: log scores need positive probabilities')
    np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-12, rtol=0)
    return aligned


def score_oof(d, candidate):
    new_all = pd.read_csv(Q3 / 'conditional_gate_trial/joint_oof.csv')
    require(set(new_all.validation) == {'pair', 'track'}, 'Unexpected OOF schemes')
    require(set(new_all.method) == {'context_gate'}, 'Expected the selected context gate only')
    assignments = np.asarray(list(itertools.product((0, 1), repeat=13)), dtype=int)
    masks = ['b' + ''.join(map(str, bits)) for bits in assignments]
    score_rows, all_rows, contributions = [], [], []
    for split in ('pair', 'track'):
        old = align_oof(pd.read_csv(Q3 / f'joint_oof_{split}_bernoulli.csv'), d, f'original/{split}')
        new = align_oof(new_all.loc[new_all.validation.eq(split)], d, f'gate/{split}')
        f = pd.read_csv(Q3 / f'joint_{split}_folds.csv').set_index('row_id', verify_integrity=True).loc[d.row_id]
        require(len(f) == len(d) and np.array_equal(f.expID, d.expID), f'{split}: frozen fold identity differs')
        require(np.array_equal(new.fold, f.fold), f'{split}: old and new are not the same held-out folds')
        require(np.array_equal(new.pair_track, d.pair_track), f'{split}: held-out track mapping differs')
        for field in ('Distance', 'Npenguins', 'VocalNcallsBefore', 'h', 'v_any', 'a_flag'):
            require(np.array_equal(new[field], d[field]), f'{split}: new OOF predictors/endpoints differ')
        grouping = pd.DataFrame({'expID': d.expID.to_numpy(), 'track': d.pair_track.to_numpy(), 'fold': f.fold.to_numpy()})
        require(grouping.groupby('expID').fold.nunique().eq(1).all(), f'{split}: pair split across folds')
        if split == 'track':
            require(grouping.groupby('track').fold.nunique().eq(1).all(), 'Natural track split across folds')
        # Positive means selected gate is worse: NLL(new)-NLL(old).
        diff = np.log(old[PROBS].to_numpy()) - np.log(new[PROBS].to_numpy())
        rows, state = np.arange(len(d)), d.state_main.to_numpy()
        nominal = diff[rows, state]
        alt_state = state - 2 * candidate.to_numpy(dtype=int)
        alternate = diff[rows, alt_state]
        adjust = (alternate - nominal)[candidate.to_numpy()]
        values = np.asarray([nominal.mean() + np.dot(bits, adjust) / len(d) for bits in assignments])
        lower, upper = np.minimum(nominal, alternate).mean(), np.maximum(nominal, alternate).mean()
        np.testing.assert_allclose([lower, upper], [values.min(), values.max()], atol=1e-12, rtol=0)
        require(len(values) == 8192, 'Expected all 2^13 label assignments')
        score_rows.append(dict(validation=split, n=len(d), possible_labels=len(values),
                               nominal_new_minus_old_nll=nominal.mean(),
                               all_candidates_flipped_difference=alternate.mean(),
                               min_difference=lower, max_difference=upper))
        all_rows.append(pd.DataFrame({'validation': split, 'assignment_id': np.arange(8192),
                                      'flip_bits_candidate_order': masks, 'n_flipped': assignments.sum(axis=1),
                                      'new_minus_old_nll': values}))
        contributions.extend(dict(validation=split, csv_line=int(line), delta_nll_difference_per_flip=float(change / len(d)))
                             for line, change in zip(CANDIDATE_LINES, adjust))
    return pd.DataFrame(score_rows), pd.concat(all_rows, ignore_index=True), pd.DataFrame(contributions)


def continuous_budget(model, row):
    """The original fixed contact-only scenario; no weights or time-clock search."""
    require(row.goal == 'contact' and row.contact_weight == 1 and row.available_time_s == 60
            and row.contact_retention == 1 and row.recruitment_retention == 1,
            'Only unthinned contact (weight=1, full 60 seconds) is authorized here')
    require(row.Context == 'commuting' and row.signal_loss == 0 and row.tau == .5
            and row.Npenguins == 8 and row.VocalNcallsBefore == 0 and row.kappa == KAPPA,
            'Unsupported Q4 condition or threshold')
    require(row.support_status == 'supported_marginal_bounds', 'Unsupported continuous range')
    near, far = float(row.support_min_m), float(row.joint_radius_m)
    require(near < far <= row.support_max_m and row.joint_status in ('crossing', 'right_censored'),
            'Expected a nonempty supported near-continuous Q4 range')
    interval = json.loads(row.joint_pass_intervals)[0]
    np.testing.assert_allclose(interval, [near, far], atol=1e-9, rtol=0)
    prob = lambda distance: net_probability(model, row.CallType, row.Context, distance, 0., 1.)
    def holds(cutoff):
        roots = net_threshold_roots(model, row.CallType, row.Context, 0., 1., cutoff, near, far)
        return continuous_range(prob, cutoff, near, far, roots).status == 'right_censored'
    low, high = KAPPA, .999999
    require(holds(low) and not holds(high), 'Cannot bracket the continuous minimum')
    for _ in range(BISECTION_STEPS):
        midpoint = (low + high) / 2
        if holds(midpoint):
            low = midpoint
        else:
            high = midpoint
    require(holds(low) and not holds(high), 'Continuous pass/fail bracket verification failed')
    require(high - low <= (.999999 - KAPPA) / 2**BISECTION_STEPS + 1e-14,
            'Continuous tolerance bracket is too wide')
    return dict(call=row.CallType, near_m=near, far_m=far, radius_status=row.joint_status,
                minimum_advantage_lower=low, minimum_advantage_upper=high,
                admissible_differential_bias_lower_pp=100 * (low - KAPPA),
                admissible_differential_bias_upper_pp=100 * (high - KAPPA))


def q4_tables(model):
    functions = pd.read_csv(Q4 / 'functions.csv')
    picked = functions.loc[(functions.goal == 'contact') & (functions.Context == 'commuting')
                           & (functions.Distance == 100) & (functions.signal_loss == 0)
                           & (functions.tau == .5) & functions.comparison_supported].copy()
    require(len(picked) == 3 and set(picked.CallType) == set(CALLS), 'Expected three supported 100 m contact conditions')
    require(picked.Npenguins.eq(8).all() and picked.VocalNcallsBefore.eq(0).all()
            and picked.kappa.eq(KAPPA).all(), 'Q4 point contrast is not the fixed baseline')
    for row in picked.itertuples(index=False):
        pn = model.probability(row.CallType, 'commuting', 100, 'contact')
        pc = model.probability('control', 'commuting', 100, 'contact')
        np.testing.assert_allclose([pn, pc, pn - pc], [row.p60, row.control_p60, row.delta60], atol=2e-12, rtol=0)
    picked['net_bias_to_equality_pp'] = 100 * (picked.delta60 - picked.kappa)
    picked['natural_vocal_share_to_equality'] = (picked.delta60 - picked.kappa) / picked.p60
    require(picked.natural_vocal_share_to_equality.between(0, 1).all(), 'Natural-only tipping share is infeasible')
    fields = ['CallType', 'Distance', 'Npenguins', 'VocalNcallsBefore', 'fidelity', 'tau',
              'signal_pass', 'p60', 'control_p60', 'delta60', 'kappa',
              'net_bias_to_equality_pp', 'natural_vocal_share_to_equality']
    ranges = pd.read_csv(Q4 / 'boundaries.csv', float_precision='round_trip')
    selected = ranges.query("goal=='contact' and Context=='commuting' and tau==.5 and signal_loss==0 and available_time_s==60")
    require(len(selected) == 3 and set(selected.CallType) == set(CALLS), 'Expected original three contact ranges')
    budgets = []
    for row in selected.itertuples(index=False):
        print(f'Checking complete continuous range: {row.CallType}', flush=True)
        budgets.append(continuous_budget(model, row))
    return picked[fields], pd.DataFrame(budgets)


def runtime_source_locks():
    paths = {Path(__file__).resolve(), PACKAGE / '__init__.py'}
    for name, module in list(sys.modules.items()):
        if name.split('.')[0] in ('q2', 'q3', 'q4') and getattr(module, '__file__', None):
            path = Path(module.__file__).resolve()
            if path.suffix == '.py' and path.is_relative_to(ROOT):
                paths.add(path)
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(paths)}


def compute(out, data0=None):
    locks = verified_input_locks()
    model = SignalScenario()  # Also validates the accepted gate and its certified source provenance.
    for name, digest in model.source_identity['dependency_sha256'].items():
        if name.endswith(('.json', '.csv')):
            locks[name] = digest
    source_locks = runtime_source_locks()
    d, raw_hash = load_events(data0)
    candidate, screen, cases, paired = screening(d)
    scores, assignments, contributions = score_oof(d, candidate)
    tipping, budgets = q4_tables(model)
    tables = dict(zip(CSV_NAMES, (screen, cases, paired, scores, assignments, contributions, tipping, budgets)))
    out.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        save(out / name, frame)
    summary = {
        'version': VERSION, 'refitted': False, 'formal_labels_changed': False,
        'rows': 278, 'pairs': 139, 'natural_tracks': 28,
        'official_events': {'heads': 68, 'vocal_any': 85, 'approach_flag': 23},
        'alternate_definitions_not_used': {'vocal_original': 81, 'approach_nonempty_time': 28},
        'natural_vocal_events': 78, 'control_vocal_events': 7,
        'natural_rows_with_definite_different_type': 65,
        'candidate_csv_lines': CANDIDATE_LINES, 'assignments_per_validation': 8192,
        'assignment_bit_encoding': 'b-prefixed 13 bits in candidate_csv_lines order; 1 changes that hypothetical V label to 0. The prefix preserves leading zeroes in CSV readers.',
        'modflat_rule': 'Not treated as a definite different type or assigned to flat/mod; it remains ambiguous in this conservative screen.',
        'candidate_meaning': 'Hypothetical susceptibility to a pure assigned-playback-copy explanation; not evidence of actual source misattribution.',
        'mechanism_scope': 'Only 13 natural V=1 labels may change to V=0. Controls, H, A, predictions, folds and clocks stay frozen.',
        'vr_count_mismatch_csv_lines': screen.loc[~screen.vr_count_matches_calls, 'csv_line'].tolist(),
        'paired_distance_mismatches': 90, 'paired_group_size_mismatches': 2,
        'paired_bounds_interpretation': 'Conditional descriptive bounds under this single mechanism, not confidence intervals or a causal effect.',
        'score_interpretation': 'NLL(selected gate)-NLL(original joint), equal weight per one of 278 recording rows; negative favors gate. Assignments are possibilities, not posterior draws.',
        'selection_limit': 'Frozen OOF models were chosen during prior exploration on this dataset; this is not independent model-selection validation or refitting under corrected labels.',
        'q4_scope': {'Context': 'commuting', 'goal': 'contact', 'contact_weight': 1,
                     'signal_loss': 0, 'tau': .5, 'kappa': KAPPA, 'available_time_s': 60,
                     'Npenguins': 8, 'VocalNcallsBefore': 0, 'bisection_steps': BISECTION_STEPS},
        'q4_error_interpretation': 'Worst constant downward differential bias in natural-minus-control 60-second contact probability, over the entire original supported near-continuous range. This is a sensitivity budget, not an estimated false-positive rate.',
        'q4_point_share_interpretation': 'Point-only hypothetical natural false-source share with the control fixed; not a universal contamination estimate. Preserve signal_pass, including false for flat at 100 m.',
        'continuous_minimum_method': '18-step cutoff bisection; each step uses Q4 certified threshold-root isolation and complete near-continuous pass-set checks, not a distance grid or endpoint-only minimum.',
        'sample_video_used_as_training_data': False,
    }
    write_json(out / 'summary.json', summary)
    # No README locks or local absolute paths. Existing main artifacts are checked before/after.
    for relative, expected in {**locks, **source_locks}.items():
        require(sha(ROOT / relative) == expected, f'Input/source changed during the audit: {relative}')
    manifest = {'version': VERSION, 'original_data02_sha256': raw_hash,
                'default_input_mode': 'registered_derived_events_and_frozen_oof_q4',
                'registered_inputs_sha256': dict(sorted(locks.items())),
                'runtime_sources_sha256': source_locks,
                'libraries': {name: version(name) for name in ('numpy', 'pandas', 'scipy')},
                'output_sha256': {name: sha(out / name) for name in (*CSV_NAMES, 'summary.json')}}
    write_json(out / 'model_manifest.json', manifest)
    return summary


def verify(data0=None):
    manifest = read_json(RESULTS / 'model_manifest.json')
    require(manifest['version'] == VERSION, 'Audit version differs')
    for category in ('registered_inputs_sha256', 'runtime_sources_sha256'):
        for relative, expected in manifest[category].items():
            path = (ROOT / relative).resolve()
            require(path.is_relative_to(ROOT) and sha(path) == expected, f'Changed locked dependency: {relative}')
    for name, expected in manifest['output_sha256'].items():
        require(sha(RESULTS / name) == expected, f'Changed audit result: {name}')
    with TemporaryDirectory(prefix='.model-verify-', dir=PACKAGE) as temporary:
        fresh = Path(temporary)
        summary = compute(fresh, data0)
        for name in CSV_NAMES:
            pd.testing.assert_frame_equal(pd.read_csv(fresh / name), pd.read_csv(RESULTS / name),
                                          check_dtype=False, check_exact=False, atol=1e-11, rtol=1e-10)
        require(read_json(fresh / 'summary.json') == read_json(RESULTS / 'summary.json'), 'Summary replay differs')
    print(json.dumps({'verified': True, 'tables': len(CSV_NAMES), 'assignments_per_scheme': 8192,
                      'original_data02_rechecked': data0 is not None, 'main_inputs_unchanged': True}))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true', help='Recompute in a temporary folder; never rewrite published results')
    parser.add_argument('--data0', type=Path, help='Optional original Data02 for exact hash and raw-column cross-check')
    args = parser.parse_args()
    if args.verify:
        verify(args.data0)
    else:
        with TemporaryDirectory(prefix='.model-build-', dir=PACKAGE) as temporary:
            staged = Path(temporary)
            summary = compute(staged, args.data0)
            RESULTS.mkdir(exist_ok=True)
            for name in (*CSV_NAMES, 'summary.json', 'model_manifest.json'):
                publish_file(staged / name, RESULTS / name, staged.name)
        print(json.dumps({'written': 'research/vocal_attribution/results',
                          'candidates': len(summary['candidate_csv_lines']), 'assignments_per_scheme': 8192}))


if __name__ == '__main__':
    main()
