"""Render Q2 figures; optional --qa-tools enables the skill's alignment gate."""
import argparse
import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd
import numpy as np
from .__main__ import CALLS, METRICS

COLORS = ['#247399', '#B87528', '#597745']
LABELS = ['Spectrogram','Amplitude spectrum','Envelope']
CALL_LABELS = ['Flat','Modulated','Two-voice']


def main():
    ap=argparse.ArgumentParser(__doc__)
    ap.add_argument('--out',type=Path,default=Path('results/q2'))
    ap.add_argument('--qa-tools',type=Path)
    args=ap.parse_args(); out=args.out/'figures'; out.mkdir(exist_ok=True)
    if args.qa_tools:
        sys.path.insert(0,str(args.qa_tools))
        from audit_panel_alignment import require_matplotlib_panel_alignment
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':8,
        'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,
        'pdf.fonttype':42,'svg.fonttype':'none','legend.frameon':False})
    def save(fig,name):
        fig.canvas.draw()
        if args.qa_tools:
            require_matplotlib_panel_alignment(fig, json_out=str(out/f'{name}.alignment.json'),
                tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True)
        fig.savefig(out/f'{name}.pdf')
        fig.savefig(out/f'{name}.svg')
        fig.savefig(out/f'{name}.png',dpi=600)
        plt.close(fig)
    s=pd.read_csv(args.out/'distance_summary.csv')
    curves=pd.read_csv(args.out/'fitted_curves.csv')
    fig,axes=plt.subplots(1,3,figsize=(180/25.4,80/25.4),sharey=True)
    fig.subplots_adjust(left=.08,right=.97,bottom=.27,top=.77,wspace=.20)
    for k,(ax,call) in enumerate(zip(axes,CALLS)):
        for i,metric in enumerate(METRICS):
            g=s[(s.call==call)&(s.metric==metric)].sort_values('distance_m')
            ax.scatter(g.distance_m,g['mean'],color=COLORS[i],s=14,zorder=3,linewidths=0)
            for method,style,alpha in [('M3','--',.45),('M4','-',1.)]:
                c=curves[(curves.call==call)&(curves.method==method)].sort_values('distance_m')
                ax.plot(c.distance_m,c[metric],style,color=COLORS[i],alpha=alpha,lw=1.2)
        ax.set(xlim=(0,260),ylim=(0,1),xticks=[4,64,128,256],yticks=[0,.25,.5,.75,1],
               xlabel='Distance (m)',title=f'{chr(97+k)}  {CALL_LABELS[k]}')
    axes[0].set_ylabel('Mean correlation')
    fig.legend([Line2D([0],[0],color=c,lw=1.5) for c in COLORS], LABELS,
               loc='upper center',bbox_to_anchor=(.5,.995),ncol=3)
    fig.text(.5,.055,'Points: observed means   Solid: M4   Dashed: M3   Reference recording: 1 m',
             ha='center',fontsize=7)
    save(fig,'main_curves')
    st=pd.read_csv(args.out/'threshold_stability.csv')
    fig,axes=plt.subplots(1,2,figsize=(180/25.4,80/25.4),sharey=True)
    fig.subplots_adjust(left=.10,right=.98,bottom=.23,top=.77,wspace=.16)
    for ax,rule,title in zip(axes,['mean','all'],['a  Equal-weight mean','b  All three metrics pass']):
        for i,call in enumerate(CALLS):
            g=st[(st.method=='M4')&(st.call==call)&(st.rule==rule)].sort_values('threshold')
            ax.plot(g.threshold,g.baseline_radius_m,color=COLORS[i],lw=1.5)
            full=g.crossings==g.scenarios
            ax.fill_between(g.threshold,g.min_crossing_m,g.max_crossing_m,
                            where=full,color=COLORS[i],alpha=.13,linewidth=0)
        ax.set(xlim=(.4,.9),ylim=(0,260),xticks=[.4,.5,.6,.7,.8,.9],
               yticks=[0,64,128,192,256],xlabel='Correlation threshold',title=title)
    axes[0].set_ylabel('Continuous range endpoint (m)')
    fig.legend([Line2D([0],[0],color=c,lw=1.5) for c in COLORS],CALL_LABELS,
               loc='upper center',bbox_to_anchor=(.5,.995),ncol=3)
    fig.text(.5,.09,'Bands: baseline, median and five interior-distance deletions; no confidence intervals.',
             ha='center',fontsize=7)
    fig.text(.5,.045,'Bands stop if any scenario has no in-window crossing; missing line means failure at 4 m.',
             ha='center',fontsize=7)
    save(fig,'threshold_sensitivity')


if __name__=='__main__':main()
