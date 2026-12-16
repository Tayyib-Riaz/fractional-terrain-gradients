# Fig. 11: what tuning adds over a setting fixed in the development region (tuned minus fixed gain), per attribute family,
# for the 14 external region-type combinations; whiskers 95% intervals (corrected resampled t).
import numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import stats
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.5,'axes.linewidth':0.6,'savefig.dpi':600})
T=pd.read_csv('outputs/benchmarks/transfer_contrast_by_region.csv'); INK='#1d1d1b'
TC={'RF':'#2a78d6','Slide':'#1baf7a','DF':'#eb6834','Spread':'#8e5bb5'}; MK={'RF':'o','Slide':'s','DF':'^','Spread':'D'}; TN={'RF':'Rockfall','Slide':'Slide','DF':'Flow','Spread':'Spread'}
FAM=[('Fractional order','loss_frac','loss_frac_se'),('Smoothed slope','loss Smoothed slope','loss Smoothed slope se'),('Local relief','loss Local relief','loss Local relief se'),('Topographic position','loss TPI','loss TPI se')]
y=[];yy=0;prev=None;breaks=[]
for _,r in T.iterrows():
    if prev is not None and r.region!=prev: yy+=0.6; breaks.append(yy-0.8)
    y.append(yy); yy+=1; prev=r.region
T['y']=y; fig,axs=plt.subplots(1,4,figsize=(7.4,3.3),sharey=True,gridspec_kw=dict(wspace=0.08))
for ax,(pn,(nm,c,cs)) in zip(axs,zip('abcd',FAM)):
    ax.axvspan(0,0.09,color='#f0f0ec',lw=0); ax.axvline(0,color=INK,lw=0.6)
    for b in breaks: ax.axhline(b,color='#d0cfc9',lw=0.5)
    for _,r in T.iterrows():
        ci=stats.t.ppf(0.975,r.n-1)*r[cs]; ax.errorbar(r[c],r.y,xerr=ci,fmt=MK[r.type],ms=3.6,color=TC[r.type],elinewidth=0.8,capsize=0,mew=0)
    m=T[c].mean(); ax.axvline(m,color=INK,lw=0.8,ls='--'); ax.text(m+0.0015 if m>=0 else m+0.0015,-1.0,f'mean {m:+.3f}'.replace('-','−'),fontsize=5.8,color=INK,va='center')
    ax.set_title(f'({pn})  {nm}',loc='left',fontsize=7.6,fontweight='bold'); ax.set_xlim(-0.024,0.088); ax.set_xticks([0,0.04,0.08]); ax.tick_params(labelsize=6.4,length=2.5)
    for s in ('top','right','left'): ax.spines[s].set_visible(False)
    ax.tick_params(axis='y',length=0)
axs[0].set_yticks(T.y); axs[0].set_yticklabels([f'{r.region} · {TN[r.type]}' for _,r in T.iterrows()],fontsize=6.3); axs[0].set_ylim(T.y.max()+0.7,-1.7)
fig.supxlabel('Gain when tuned inside the training folds minus gain at the setting fixed in the development region (ΔAUC)',fontsize=6.8,y=-0.01)
axs[3].text(0.086,T.y.max()+0.35,'tuning helps →',fontsize=5.8,color='#555',ha='right',va='center')
for e in ('png','pdf','svg'): fig.savefig(f'outputs/figures/Fig11_tuning_benefit.{e}',bbox_inches='tight',pad_inches=0.04)
