# Figure S2: change in AUC from G0.6 vs terrain-only baseline AUC (17 region-type combinations)
import sys,numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import stats
sys.path.insert(0,'code'); from v4_lib import load,eff,NM
OUT=sys.argv[1] if len(sys.argv)>1 else 'outputs/benchmarks'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.5,'axes.linewidth':0.6,'savefig.dpi':600})
TC={'RF':'#2a78d6','DF':'#eb6834','Slide':'#1baf7a','Spread':'#8e5bb5'}
MK={'mz12':'o','nv30':'s','waR10':'^','waT10':'v','dk':'D','wc':'P'}
RN={'mz12':'Muzaffarabad (dev.)','nv30':'Neelum Valley','waR10':'Mount Rainier','waT10':'Thurston bluffs','dk':'Denmark','wc':'Wenchuan'}
rows=[]
for r in RN:
    A=load(r,'v3')
    for t in [x for x in ('RF','Slide','DF','Spread') if x in A.type.unique()]:
        e=eff(A,t,'T9+G*'); b=A[(A.type==t)&(A.set=='T9')].auc.mean()
        rows.append(dict(region=r,type=t,baseline=b,dauc=e['m'],se=e['se'],n=e['n']))
T=pd.DataFrame(rows); T.to_csv(f'{OUT}/figS2_gain_vs_baseline.csv',index=False)
rho,p=stats.spearmanr(T.baseline,T.dauc); print(T.round(4).to_string()); print(f'n={len(T)} Spearman rho={rho:.3f} (descriptive p={p:.4f})')
fig,ax=plt.subplots(figsize=(3.6,2.9))
ax.axvspan(0.90,1.0,color='#eeeeea',lw=0); ax.axhline(0,color='#1d1d1b',lw=0.6)
for _,q in T.iterrows():
    dev=q.region=='mz12'
    ax.errorbar(q.baseline,q.dauc,yerr=q.se,fmt=MK[q.region],ms=4.2,color=TC[q.type],mfc='white' if dev else TC[q.type],mew=0.9,elinewidth=0.7,capsize=0)
from matplotlib.lines import Line2D
h=[Line2D([],[],ls='',marker=MK[r],color='#555',mfc='white' if r=='mz12' else '#555',ms=4,label=RN[r]) for r in RN]+[Line2D([],[],ls='',marker='o',color=TC[t],ms=4,label=NM[t]) for t in TC]
ax.legend(handles=h,fontsize=5.6,frameon=False,loc='upper right',ncol=2,handletextpad=0.3,columnspacing=0.8)
ax.set_xlabel('Terrain-only AUC (nine terrain factors)'); ax.set_ylabel('ΔAUC when G$_{0.6}$ is added')
ax.text(0.02,0.03,f'Spearman ρ = {rho:.2f} (descriptive)',transform=ax.transAxes,fontsize=6.4)
for s in ('top','right'): ax.spines[s].set_visible(False)
ax.set_xlim(0.6,1.0)
for ext in ('png','pdf','svg'): fig.savefig(f'outputs/figures/FigS2_gain_vs_baseline.{ext}',bbox_inches='tight',pad_inches=0.04)
