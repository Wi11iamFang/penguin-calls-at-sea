"""Two focused plots from the structure/decision exploration; no model fitting."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .functional import FrozenM7

ROOT = Path(__file__).resolve().parents[2]
COLORS = {'acoustic': '#247399', 'mean': '#247399', 'geometric': '#B87528',
          'min': '#75649A', 'envelope': '#404040'}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def export(fig, out, name, qa_tools=None):
    fig.canvas.draw()
    if qa_tools is not None:
        sys.path.insert(0, str(qa_tools))
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(fig, json_out=out / (name + '.alignment.json'), strict=True)
    else:
        (out / (name + '.alignment.json')).write_text(json.dumps({
            'status': 'NOT APPLICABLE', 'reason': 'Single comparable plot area'}), encoding='utf-8')
    fig.savefig(out / f'{name}.pdf', format='pdf', facecolor='white')
    fig.savefig(out / f'{name}.svg', format='svg', facecolor='white')
    fig.savefig(out / f'{name}.png', format='png', dpi=600, facecolor='white')
    plt.close(fig)


def render(source, qa_tools=None):
    source = Path(source)
    out = source / 'figures'
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
        'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7,
        'ytick.labelsize': 8, 'legend.fontsize': 7,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.linewidth': .8, 'pdf.fonttype': 42, 'svg.fonttype': 'none',
        'legend.frameon': False, 'savefig.dpi': 600,
    })

    differences_path = source / 'structure/paired_differences.csv'
    differences = pd.read_csv(differences_path)
    selected = differences[(differences.method == 'acoustic') &
                           (differences.reference == 'free') &
                           (differences.metric == 'brier') &
                           differences.subset.isin(['all', 'natural'])].copy()
    order = [('pair', 'all'), ('pair', 'natural'), ('track', 'all'), ('track', 'natural')]
    rows = []
    for validation, subset in order:
        row = selected[(selected.validation == validation) & (selected.subset == subset)]
        if len(row) != 1:
            raise ValueError('Expected four prespecified acoustic-minus-free comparisons')
        rows.append(row.iloc[0])
    selected = pd.DataFrame(rows).reset_index(drop=True)
    selected.to_csv(out / 'compression_effect_source.csv', index=False, lineterminator='\n')
    fig, ax = plt.subplots(figsize=(180 / 25.4, 84 / 25.4))
    fig.subplots_adjust(left=.25, right=.97, bottom=.22, top=.80)
    y = np.arange(4)[::-1]
    for i, row in selected.iterrows():
        ax.hlines(y[i], row.lower, row.upper, color=COLORS['acoustic'], linewidth=1.4)
        ax.plot([row.lower, row.upper], [y[i], y[i]], '|', color=COLORS['acoustic'], markersize=6)
        ax.plot(row.difference, y[i], 'o' if row.subset == 'all' else 's',
                color=COLORS['acoustic'], markersize=5)
    ax.axvline(0, color='#777777', linewidth=.8)
    ax.axvline(.002, color=COLORS['geometric'], linewidth=1, linestyle='--')
    ax.text(.99, 1.06, 'Tolerance +0.002 (dashed)', transform=ax.transAxes,
            fontsize=7, ha='right', va='bottom')
    ax.set_yticks(y, ['Paired trials | All', 'Paired trials | Natural calls',
                     'Natural tracks | All', 'Natural tracks | Natural calls'])
    ax.set_ylim(-.45, 3.45)
    ax.set_xlabel('Change in Brier score: acoustic minus free (lower is better)')
    ax.ticklabel_format(axis='x', style='plain', useOffset=False)
    ax.grid(axis='x', color='#ECECEC', linewidth=.6)
    ax.set_axisbelow(True)
    export(fig, out, 'compression_effect', qa_tools)

    curves_path = ROOT / 'results/q2/fusion/fitted_parameters.json'
    distances = np.unique(np.r_[np.linspace(4, 150, 401), 4, 8, 16, 32, 50, 64, 100, 128, 150])
    frame = pd.DataFrame({'CallType': 'tv', 'Distance': distances})
    parts = FrozenM7(curves_path).evaluate(frame)
    s, a, envelope = parts.T
    threshold = .70
    arithmetic = 3 * threshold - s - a
    arithmetic = np.where(arithmetic <= 1, np.maximum(arithmetic, 0), np.nan)
    geometric = threshold ** 3 / (s * a)
    geometric = np.where(geometric <= 1, geometric, np.nan)
    strict = np.where((s >= threshold) & (a >= threshold), threshold, np.nan)
    floor_data = pd.DataFrame({'distance_m': distances, 'spectrogram': s,
        'amplitude_spectrum': a, 'frozen_envelope': envelope,
        'required_mean_equal': arithmetic, 'required_geometric_equal': geometric,
        'required_hard_min': strict, 'threshold': threshold, 'call': 'tv'})
    floor_data.to_csv(out / 'envelope_requirement_source.csv', index=False, lineterminator='\n')
    fig, ax = plt.subplots(figsize=(180 / 25.4, 88 / 25.4))
    fig.subplots_adjust(left=.13, right=.97, bottom=.21, top=.80)
    ax.plot(distances, arithmetic, color=COLORS['mean'], label='Mean: minimum envelope', linewidth=1.5)
    ax.plot(distances, geometric, color=COLORS['geometric'], label='Geometric: minimum envelope', linewidth=1.5)
    ax.plot(distances, strict, color=COLORS['min'], label='All required: minimum envelope', linewidth=1.5, linestyle=':')
    ax.plot(distances, envelope, color=COLORS['envelope'], label='Frozen M7 envelope', linewidth=1.7, linestyle='--')
    ax.set(xlim=(4, 150), ylim=(0, 1), xlabel='Distance (m)',
           ylabel='Envelope correlation: required or predicted')
    ax.set_xticks([4, 32, 64, 100, 150])
    ax.set_yticks([0, .25, .5, .75, 1])
    ax.legend(loc='lower left', bbox_to_anchor=(0, 1.02), ncol=2, borderaxespad=0,
              handlelength=2.4, columnspacing=2.0)
    ax.grid(axis='y', color='#ECECEC', linewidth=.6)
    ax.set_axisbelow(True)
    export(fig, out, 'envelope_requirement', qa_tools)

    manifest = {'backend': 'Python/matplotlib', 'single_panel_figures': True,
        'formats': ['pdf', 'svg', 'png'], 'png_dpi': 600, 'width_mm': 180,
        'script_sha256': digest(__file__),
        'input_sha256': {'structure/paired_differences.csv': digest(differences_path),
                         'frozen_M7_parameters': digest(curves_path)},
        'uncertainty_scope': '95% cluster-composition range of fixed OOF differences; no refitting',
        'requirement_scope': 'conditional inversion of three existing equal-weight rules, tau=.70; not animal recognition',
        'source_rows': {'compression_effect': len(selected), 'envelope_requirement': len(floor_data)}}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps({'figures': ['compression_effect', 'envelope_requirement'],
                      'output': out.as_posix()}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT / 'results/q2/structure_decision')
    parser.add_argument('--qa-tools', type=Path)
    args = parser.parse_args()
    render(args.source, args.qa_tools)
