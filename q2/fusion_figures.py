"""Render the fused Q2 evidence from results, without refitting any model.

Run ``python -m q2.fusion_figures --out results/q2/fusion --qa-tools PATH``.
The optional QA directory must contain the nature-figure audit scripts.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

CALLS = ('flat', 'modulated', 'twovoice')
CALL_LABELS = ('Flat', 'Modulated', 'Two-voice')
METRICS = ('spectrogram', 'amplitude_spectrum', 'envelope')
METRIC_LABELS = ('Spectrogram', 'Amplitude spectrum', 'Envelope')
COLORS = ('#247399', '#B87528', '#597745')
DISTANCES = np.array([4., 8., 16., 32., 64., 128., 256.])


def _curve(frame, model, call):
    group = frame[(frame.model_id == model) & (frame.call == call)].sort_values('distance_m')
    if group.empty or not np.all(np.diff(group.distance_m) > 0):
        raise ValueError(f'Missing or unordered curve: {model}/{call}')
    if group.distance_m.min() < 4 or group.distance_m.max() > 256:
        raise ValueError('Figures must not extrapolate beyond the observed distance window')
    return group


def _range(ranges, model, call, rule, threshold):
    group = ranges[(ranges.model_id == model) & (ranges.call == call) &
                   (ranges.rule == rule) & (ranges.scenario == 'baseline') &
                   (ranges.weight == 'equal') & np.isclose(ranges.threshold, threshold)]
    if len(group) != 1:
        raise ValueError(f'Expected one threshold record: {model}/{call}/{rule}/{threshold}')
    return group.iloc[0]


def _range_label(row):
    if row.status == 'crossing':
        return f'{row.radius_m:.1f} m'
    if row.status == 'right_censored':
        return f'>={row.support_max_m:g} m'
    if row.status == 'below_near':
        return f'Fails at {row.support_min_m:g} m'
    return 'Unsupported'


def render(result_dir, qa_tools=None):
    result_dir = Path(result_dir)
    qa_tools = Path(qa_tools) if qa_tools is not None else None
    out = result_dir / 'figures'
    out.mkdir(parents=True, exist_ok=True)
    if qa_tools:
        sys.path.insert(0, str(qa_tools))
        from audit_panel_alignment import require_matplotlib_panel_alignment
    summary = pd.read_csv(result_dir/'distance_summary.csv')
    curves = pd.read_csv(result_dir/'fitted_curves.csv')
    ranges = pd.read_csv(result_dir/'threshold_ranges.csv')
    stability = pd.read_csv(result_dir/'threshold_stability.csv')
    if len(summary) != 63 or summary.duplicated(['call','metric','distance_m']).any():
        raise ValueError('Expected all 63 distance-level source summaries')
    raw = summary.pivot(index=['call','distance_m'], columns='metric', values='mean')
    raw = raw.loc[:, list(METRICS)]
    if raw.isna().any().any():
        raise ValueError('Cannot aggregate incomplete distance-level summaries')
    raw['equal_mean'] = raw.mean(axis=1)
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
        'font.size': 8, 'axes.titlesize': 8, 'axes.spines.top': False,
        'axes.spines.right': False, 'axes.linewidth': .7, 'legend.frameon': False,
        'pdf.fonttype': 42, 'svg.fonttype': 'none', 'svg.hashsalt': 'q2-fusion-v2',
    })
    names = []
    def save(fig, name):
        fig.canvas.draw()
        if qa_tools:
            require_matplotlib_panel_alignment(
                fig, json_out=str(out/f'{name}.alignment.json'),
                tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True)
        else:
            (out/f'{name}.alignment.json').write_text(json.dumps({
                'status':'not_audited', 'reason':'Pass --qa-tools to run the strict alignment gate.'
            }, indent=2), encoding='utf-8')
        fig.savefig(out/f'{name}.pdf')
        fig.savefig(out/f'{name}.svg')
        fig.savefig(out/f'{name}.png', dpi=600)
        plt.close(fig)
        names.append(name)
        if qa_tools:
            for script, extra in [
                ('audit_pdf_text.py', []),
                ('audit_figure_collisions.py', ['--json-out', str(out/f'{name}.collision.json')]),
            ]:
                command = [sys.executable, str(qa_tools/script), str(out/f'{name}.pdf'), *extra]
                completed = subprocess.run(command, capture_output=True, text=True, encoding='utf-8', errors='replace')
                (out/f'{name}.{script.removesuffix(".py")}.txt').write_text(
                    completed.stdout + completed.stderr, encoding='utf-8')
                if completed.returncode:
                    raise RuntimeError(f'{name}: {script} failed; inspect saved audit log')

    # Main result followed by a local counterexample to common monotonicity.
    fig, axes = plt.subplots(1, 2, figsize=(180/25.4, 88/25.4))
    fig.subplots_adjust(left=.09, right=.98, bottom=.27, top=.74, wspace=.27)
    for call, color in zip(CALLS, COLORS):
        c = _curve(curves, 'M7', call)
        g = raw.loc[call]
        axes[0].plot(c.distance_m, c.equal_mean, color=color, lw=1.5)
        axes[0].scatter(g.index, g.equal_mean, color=color, s=13, linewidths=0, zorder=3)
    axes[0].set(xlim=(0, 260), ylim=(.1, .9), xticks=[4,64,128,256],
                yticks=[.1,.3,.5,.7,.9], xlabel='Distance (m)', ylabel='Mean fidelity',
                title='a  S-shaped mean prediction')
    g = raw.loc['twovoice']
    axes[1].plot(g.index, g.equal_mean, '-o', color='#3C4145', ms=3.5, lw=.9, zorder=3)
    for model, style in [('M7','-'), ('M4','--')]:
        c = _curve(curves, model, 'twovoice')
        axes[1].plot(c.distance_m, c.equal_mean, style, color=COLORS[2], lw=1.5)
    axes[1].axhline(.7, color='#A9ADB0', ls=':', lw=.9)
    axes[1].set(xlim=(3,40), ylim=(.68,.82), xticks=[4,8,16,24,32,40],
                yticks=[.68,.70,.74,.78,.82], xlabel='Distance (m)',
                ylabel='Two-voice mean fidelity', title='b  Raw near-field rebound')
    fig.legend([Line2D([],[],color=c,lw=1.5) for c in COLORS], CALL_LABELS,
               loc='upper center', bbox_to_anchor=(.30,.95), ncol=3, fontsize=7,
               handlelength=1.4, columnspacing=1.)
    fig.legend([Line2D([],[],color=COLORS[2],lw=1.5),
                Line2D([],[],color=COLORS[2],ls='--',lw=1.5),
                Line2D([],[],color='#3C4145',marker='o',ms=3.5,lw=.9)],
               ['S (M7)','M4','Raw nodes'], loc='upper center',bbox_to_anchor=(.76,.95),
               ncol=3, fontsize=7,handlelength=1.4,columnspacing=1.)
    crossing = {m:_range_label(_range(ranges,m,'twovoice','mean',.7)) for m in ['M0','M7','M4']}
    at16 = float(g.loc[16,'equal_mean'])
    fig.text(.5,.11, f'Two-voice at 16 m: raw mean {at16:.5f}; horizontal dotted line: threshold 0.70.',
             ha='center',fontsize=7)
    fig.text(.5,.055, f'First 0.70 crossings: raw linear {crossing["M0"]}; S {crossing["M7"]}; M4 {crossing["M4"]}.',
             ha='center',fontsize=7)
    save(fig, 'profiles_rebound')

    # Same-model controls separate the effect of model choice from aggregation.
    fig, axes = plt.subplots(2,2,figsize=(180/25.4,142/25.4),sharex=True,sharey=True)
    fig.subplots_adjust(left=.10,right=.98,bottom=.19,top=.86,wspace=.18,hspace=.32)
    for r,rule in enumerate(['mean','all']):
        for c,model in enumerate(['M7','M4']):
            ax = axes[r,c]
            selected = (model,rule) in [('M7','mean'),('M4','all')]
            title = f'{chr(97+r*2+c)}  {"S (M7)" if model=="M7" else "M4"}: {"mean" if rule=="mean" else "all pass"}'
            title += ' [selected]' if selected else ' [control]'
            ax.set_title(title, loc='left')
            for call,color in zip(CALLS,COLORS):
                st = stability[(stability.model_id==model)&(stability.call==call)&
                               (stability.rule==rule)].sort_values('threshold')
                if st.empty:
                    raise ValueError(f'Missing stability result: {model}/{call}/{rule}')
                valid = st.baseline_status.isin(['crossing','right_censored'])
                ax.plot(st.threshold,st.baseline_radius_m.where(valid),color=color,
                        lw=1.5 if selected else 1.0,ls='-' if selected else '--')
                full = st.crossings == st.scenarios
                ax.fill_between(st.threshold,st.min_crossing_m,st.max_crossing_m,
                                where=full,color=color,alpha=.12,linewidth=0)
                below = st[st.baseline_status=='below_near']
                if not below.empty:
                    ax.scatter(below.threshold.iloc[0],4,marker='v',s=19,color=color,zorder=4)
                capped = st[st.baseline_status=='right_censored']
                if not capped.empty:
                    ax.scatter(capped.threshold.iloc[-1],256,marker='^',s=19,color=color,zorder=4)
            ax.set(xlim=(.4,.9),ylim=(0,264),xticks=[.4,.5,.6,.7,.8,.9],
                   yticks=[0,64,128,192,256])
            if r==1: ax.set_xlabel('Correlation threshold')
            if c==0: ax.set_ylabel('Range endpoint (m)')
    fig.legend([Line2D([],[],color=c,lw=1.5) for c in COLORS],CALL_LABELS,
               loc='upper center',bbox_to_anchor=(.54,.99),ncol=3)
    fig.text(.5,.095,'Bands: baseline, median and five interior-distance deletions; not confidence intervals.',
             ha='center',fontsize=7)
    fig.text(.5,.060,'A band is shown only when every setting has an in-window crossing.',
             ha='center',fontsize=7)
    fig.text(.5,.025,'Downward triangle: fails at 4 m.  Upward triangle: still passes at 256 m.',
             ha='center',fontsize=7)
    save(fig,'model_rule_thresholds')

    # Supplementary decomposition keeps the three acoustic representations visible.
    fig,axes=plt.subplots(1,3,figsize=(180/25.4,80/25.4),sharey=True)
    fig.subplots_adjust(left=.08,right=.97,bottom=.27,top=.77,wspace=.20)
    for k,(ax,call) in enumerate(zip(axes,CALLS)):
        for i,metric in enumerate(METRICS):
            g=summary[(summary.call==call)&(summary.metric==metric)].sort_values('distance_m')
            if not np.array_equal(g.distance_m.to_numpy(),DISTANCES):
                raise ValueError(f'Missing observed nodes: {call}/{metric}')
            ax.scatter(g.distance_m,g['mean'],color=COLORS[i],s=13,zorder=3,linewidths=0)
            for model,style,alpha in [('M7','-',1.),('M4','--',.60)]:
                curve=_curve(curves,model,call)
                ax.plot(curve.distance_m,curve[metric],style,color=COLORS[i],alpha=alpha,lw=1.2)
        ax.set(xlim=(0,260),ylim=(0,1),xticks=[4,64,128,256],yticks=[0,.25,.5,.75,1],
               xlabel='Distance (m)',title=f'{chr(97+k)}  {CALL_LABELS[k]}')
    axes[0].set_ylabel('Mean correlation')
    fig.legend([Line2D([],[],color=c,lw=1.5) for c in COLORS],METRIC_LABELS,
               loc='upper center',bbox_to_anchor=(.5,.995),ncol=3)
    fig.text(.5,.055,'Points: observed means   Solid: S (M7)   Dashed: M4   Reference recording: 1 m',
             ha='center',fontsize=7)
    save(fig,'component_curves')
    manifest={'figures':names,'inputs':{},'alignment_and_pdf_audits_run':bool(qa_tools),
              'uncertainty':'deterministic setting envelope, not statistical confidence',
              'visual_review':'pending; inspect all final panels after rendering'}
    for name in ['distance_summary.csv','fitted_curves.csv','threshold_ranges.csv','threshold_stability.csv']:
        manifest['inputs'][name]=hashlib.sha256((result_dir/name).read_bytes()).hexdigest()
    (out/'figure_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    captions = f'''# Q2 融合图图注及证据范围

## profiles_rebound

左：三类叫声的 S 形模型（M7）综合均值曲线，点为七个实测距离的三指标均值。
右：双声型4–40米局部放大，保留原始均值连线与M7、M4曲线，水平点线为0.7门槛。
16米处原始均值为{at16:.5f}；三种曲线从4米起的首次交点分别为
原始线性{crossing['M0']}、M7 {crossing['M7']}、M4 {crossing['M4']}。
这些值是不同曲线假设下的条件范围，不是实际辨别距离的观测真值。
数据来自distance_summary、fitted_curves和threshold_ranges，局部放大没有改变拟合数据。

## model_rule_thresholds

列为M7与M4，行为均值与三项全部过线；M7均值和M4全部过线是选定任务，另两面板是保持模型或规则不变的对照。
各线从4米起追踪连续达标段。带为基线、中位数及五次内点删距的确定性最小–最大交点，只有全部七设置都有窗内交点时才显示。
带不包含跨模型、缺失完成或新声样抽样不确定性，不是置信区间。
下三角表示基线在4米已经不达标，上三角表示到256米仍达标；全部边界状态在结果表中保留。
数据来自threshold_stability。

## component_curves

三列分别为平直、调制、双声型，三色分别为声谱、幅度谱、包络。
点为距离单元内有效相关值的均值；实线为M7，虚线为M4。三项保留用于检查具体线索的失效，不作跨文件逐行合成。
每类仅三个源声样，单元内相关值是共享录音的重复配对，点不附伪独立的生物学置信带。
数据来自distance_summary与fitted_curves。

输出宽度180毫米、字体至少7pt、PDF/SVG可编辑文字、600dpi PNG。
本次格式无需TIFF投稿文件；静态检查因此产生的TIFF警告不影响本交付约定。
最终渲染的面板对齐、PDF字体与碰撞检查结果另存于本目录；目视复核状态记录于figure_manifest.json。
'''
    (out/'captions.md').write_text(captions,encoding='utf-8')
    print('Rendered:',', '.join(names))


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--out',type=Path,default=Path('results/q2/fusion'))
    parser.add_argument('--qa-tools',type=Path)
    args=parser.parse_args()
    render(args.out,args.qa_tools)


if __name__=='__main__':main()
