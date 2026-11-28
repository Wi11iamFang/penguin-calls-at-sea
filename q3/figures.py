"""Python/matplotlib exports. Source CSVs contain every plotted estimate."""
from pathlib import Path
import json
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

CONTEXTS=['commuting','searching','after']
CN={'commuting':'赶路','searching':'寻找食物','after':'进食后'}
CALLS={'flat':'平直型','mod':'调制型','tv':'双声型'}
COLORS={'flat':'#3979A8','mod':'#C87736','tv':'#50836B'}
LABELS=['000 无行为','001 仅接近','010 仅发声','011 发声＋接近',
        '100 仅抬头','101 抬头＋接近','110 抬头＋发声','111 三种都有']

def save(fig,out,name):
    fig.canvas.draw()
    axes=[a for a in fig.axes if a.get_visible()]
    # Strict local alignment gate remains available without the optional skill package.
    boxes=np.array([[a.get_position().x0,a.get_position().y0,a.get_position().width,a.get_position().height] for a in axes])
    if len(axes)>1:
        assert np.ptp(boxes[:,2])*fig.get_figwidth()*72 < 1.5
        assert np.ptp(boxes[:,3])*fig.get_figheight()*72 < 1.5
    local={'status':'PASS','tolerance_pt':1.5,'axes_rectangles_fraction':boxes.tolist()}
    (out/f'{name}.alignment.json').write_text(json.dumps(local,indent=2),encoding='utf-8')
    skill=Path(os.environ.get('NATURE_FIGURE_SCRIPTS', Path.home()/'.codex/skills/nature-figure/scripts'))
    if skill.exists():
        sys.path.insert(0,str(skill))
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(fig,json_out=out/f'{name}.alignment.json',strict=True)
    fig.savefig(out/f'{name}.pdf',facecolor='white')
    fig.savefig(out/f'{name}.svg',facecolor='white')
    fig.savefig(out/f'{name}.png',dpi=300,facecolor='white')
    plt.close(fig)

def run(out):
    out=Path(out); fo=out/'figures'; fo.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],
       'font.size':9,'axes.unicode_minus':False,'pdf.fonttype':42,'svg.fonttype':'none',
       'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65})
    d=pd.read_csv(out/'joint_contrasts.csv',dtype={'state':str})
    for distance in [50,100,150]:
        fig,axs=plt.subplots(1,3,figsize=(10.6,5.5),sharex=True,sharey=True)
        fig.subplots_adjust(left=.17,right=.98,bottom=.20,top=.82,wspace=.16)
        for z,(ax,context) in enumerate(zip(axs,CONTEXTS)):
            ax.axvline(0,color='#808080',lw=.7)
            for j,(call,label) in enumerate(CALLS.items()):
                s=d[(d.Context==context)&(d.CallType==call)&(d.Distance==distance)].sort_values('state')
                y=np.arange(8)+(j-1)*.22
                err=np.vstack([s.delta_pp-s.track_lo,s.track_hi-s.delta_pp])
                # Percentile intervals can fail to contain a penalized point estimate.
                for yy,lo,hi in zip(y,s.track_lo,s.track_hi): ax.plot([lo,hi],[yy,yy],color=COLORS[call],lw=1,alpha=.8)
                ax.scatter(s.delta_pp,y,s=17,color=COLORS[call],marker=['o','s','^'][j],label=label,zorder=3)
            ax.set_title(f'{chr(97+z)}  {CN[context]}',loc='left',fontsize=11,pad=12)
            ax.set_yticks(range(8),LABELS); ax.set_ylim(7.65,-.65)
            ax.set_xlim(-70,50); ax.set_xticks([-60,-30,0,30]); ax.tick_params(length=3)
            ax.grid(axis='y',color='#EEEEEE',lw=.5); ax.set_axisbelow(True)
        handles,labels=axs[0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.57,.94),ncol=3,frameon=False)
        fig.supxlabel('自然叫声相对海浪对照的概率差（百分点）',y=.115,fontsize=11)
        warning='寻找食物×调制型为群体规模外推'
        if distance==150: warning+='；进食后×调制型另有距离外推'
        fig.text(.17,.052,f'{distance} 米 · 8 只 · 播放前叫声数为 0；点为模型估计，线为音轨整簇重抽样 95% 区间。',fontsize=8)
        fig.text(.17,.019,warning+'。无行为不等于未感知声音。',fontsize=8,color='#555555')
        save(fig,fo,f'joint_probability_shift_{distance}m')
    # Out-of-fold calibration is diagnostic, never training-set goodness of fit.
    cal=pd.read_csv(out/'joint_pair_calibration.csv'); cal=cal[cal.family=='selected']
    fig,axs=plt.subplots(1,4,figsize=(10.6,3.0)); fig.subplots_adjust(left=.065,right=.98,bottom=.23,top=.79,wspace=.38)
    for i,(ax,ep,cn) in enumerate(zip(axs,['heads','vocal','approach','any'],['抬头','发声','接近','任意行为'])):
        s=cal[cal.endpoint==ep]; ax.plot([0,1],[0,1],color='#BBBBBB',lw=.8,ls='--')
        ax.plot(s.predicted,s.observed,'o-',color='#3979A8',ms=4,lw=1)
        ax.set_xlim(0,1); ax.set_ylim(0,1); ax.set_xticks([0,.5,1]); ax.set_yticks([0,.5,1])
        ax.set_title(f'{chr(97+i)}  {cn}',loc='left'); ax.set_xlabel('折外预测概率')
    axs[0].set_ylabel('分箱实测率'); fig.text(.065,.93,'按 expID 整对留出 · 每项按预测概率分为五个等频组',fontsize=11)
    save(fig,fo,'joint_oof_calibration')
    # With only administrative censoring at 60 s, empirical CDF equals 1-KM.
    # Bootstrap complete pairs; this descriptive plot is not covariate-adjusted.
    events=pd.read_csv(out/'derived_events.csv'); rng=np.random.default_rng(20261126)
    ids=events.expID.unique(); boots=[pd.Series(rng.choice(ids,len(ids),replace=True)).value_counts() for _ in range(300)]
    fig,axs=plt.subplots(1,4,figsize=(10.6,3.8)); fig.subplots_adjust(left=.065,right=.98,bottom=.29,top=.76,wspace=.35)
    curve_rows=[]
    for i,(ax,ep,cn) in enumerate(zip(axs,['heads','vocal','approach','any'],['首次抬头','首次发声','首次接近','首次任意行为'])):
        for call,color in [('control','#777777'),*COLORS.items()]:
            ss=events[events.CallType==call]; times=np.sort(np.unique(np.r_[0,ss.loc[ss['event_'+ep].eq(1),'time_'+ep],60]))
            occurred=(ss['time_'+ep].to_numpy()[:,None]<=times[None,:]) & ss['event_'+ep].to_numpy(bool)[:,None]
            empirical=occurred.mean(axis=0); draws=[]
            for b in boots:
                w=ss.expID.map(b).fillna(0).to_numpy(); draws.append(w@occurred/w.sum())
            low,high=np.quantile(draws,[.025,.975],axis=0)
            label=('海浪' if call=='control' else CALLS[call])+f' (n={len(ss)})'
            ax.step(times,empirical,where='post',color=color,lw=1.3,label=label)
            ax.fill_between(times,low,high,step='post',color=color,alpha=.10,lw=0)
            for tm,p,lo,hi in zip(times,empirical,low,high):curve_rows.append({'endpoint':ep,'CallType':call,'time':tm,'cdf':p,'low':lo,'high':hi,'n':len(ss)})
        ax.set_title(f'{chr(97+i)}  {cn}',loc='left');ax.set_xlim(0,60);ax.set_ylim(0,1)
        ax.set_xticks([0,20,40,60]);ax.set_yticks([0,.5,1]);ax.set_xlabel('播放后时间（秒）')
    axs[0].set_ylabel('累计发生比例'); handles,labels=axs[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.54,.98),ncol=4,frameon=False,fontsize=8)
    fig.text(.065,.09,'原始含删失描述（情境、距离、群体规模混合）；阴影为300次整对重抽样95%区间。',fontsize=8)
    fig.text(.065,.035,'60秒未发生者仍保留；零秒事件不改写；这里只描述观察，不代表8只、固定距离的预测。',fontsize=8,color='#555555')
    pd.DataFrame(curve_rows).to_csv(out/'survival_figure_source.csv',index=False)
    save(fig,fo,'survival_observed_cumulative')
    contract='''# 第三问原诊断图与补图

以下说明逐距离的原八格差值图、校准图及实测累计比例图。当前主文四张图见[第三问正文](../../q3/README.md)，由 q3.paper_figures 从存档结果重建。

主要问题：固定情境、距离、群体规模和播放前发声，换成自然声后八种回应组合的概率如何变化？
三个面板按三种情境展开，50、100 和 150 米各有一张差值图。每张保留 000–111 全部八格。模型估计与自然音轨整簇重抽样的 95% 区间取自 joint_contrasts.csv。差值为同条件下两种播放的概率之差。区间固定模型选择，条件于唯一的海浪录音。
导出Python/matplotlib的PDF、SVG（文本可编辑）、300dpi PNG。最终画布10.6×5.5英寸，可用于横向排版，文字不低于8pt。源数据与脚本同步交付。所有面板对齐在导出前检查；PDF字号和碰撞检查另存QA文件。校准图不作独立假设检验，不以五个分箱证明个别稀疏条件可靠。
'''
    (out/'figure_contract.md').write_text(contract,encoding='utf-8')

if __name__=='__main__': run(Path(__file__).resolve().parents[1]/'results/q3')
