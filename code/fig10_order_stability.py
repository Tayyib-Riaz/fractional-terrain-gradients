# Fig. 10: gain over the nine terrain factors against the fractional order in every region (a-c; external profiles exploratory)
# and Muzaffarabad rockfall profile with real terrain around the study area (d).
import sys,glob,numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0,'code'); from v4_lib import load
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.5,'axes.linewidth':0.6,'savefig.dpi':600})
AL=[0.4,0.5,0.6,0.7,0.8,0.9,1.0]; INK='#1d1d1b'
def ext(r,t):
    A=pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'rep/v4_{r}_rf_fixed_alpha*.csv'))]).drop_duplicates(['run','type','set']); O=load(r,'v3')
    if t not in A.type.unique(): return None
    b=A[(A.type==t)&(A.set=='T9')].set_index('run').auc; out=[]
    for a in AL:
        x=(O[(O.type==t)&(O.set=='T9+G1')] if a==1.0 else A[(A.type==t)&(A.set==('T9+G*' if a==0.6 else f'T9+r{a}'))]).set_index('run').auc; out.append((x-b).dropna().mean())
    return out
def dev(D,t):
    b=D[(D.type==t)&(D.set=='T9')].set_index('run').auc; return [(D[(D.type==t)&(D.set==f'T9+r{a}')].set_index('run').auc-b).mean() for a in AL]
O=pd.read_csv('rep/cv_mz12_dev.csv')
ST={'mz12':('Muzaffarabad (development)',INK,'o'),'nv30':('Neelum Valley','#0072b2','s'),'waR10':('Mount Rainier','#d55e00','^'),'waT10':('Thurston bluffs','#009e73','v'),'dk':('Denmark','#cc79a7','D'),'wc':('Wenchuan','#e69f00','P')}
fig,axs=plt.subplots(1,4,figsize=(7.4,2.35),gridspec_kw=dict(wspace=0.10))
for ax,(pn,t,nm) in zip(axs[:3],(('a','RF','Rockfall'),('b','Slide','Slide'),('c','DF','Flow'))):
    ax.axhline(0,color=INK,lw=0.5); ax.axvline(0.6,color='#8a8882',lw=0.7,ls=':')
    for k,(lab,col,mk) in ST.items():
        y=dev(O,t) if k=='mz12' else ext(k,t)
        if y is None: continue
        ax.plot(AL,y,'-',color=col,marker=mk,ms=3.3,lw=1.1,mfc='white' if k=='mz12' else col,mew=0.8,label=lab,zorder=3 if k!='mz12' else 2)
    ax.set_title(f'({pn})  {nm}',loc='left',fontsize=7.8,fontweight='bold'); ax.set_ylim(-0.012,0.041)
for ax in axs[1:]: ax.set_yticklabels([])
axs[0].set_ylabel('ΔAUC over nine terrain factors'); axs[0].text(0.615,0.0395,'fixed\norder',fontsize=5.8,color='#555',va='top')
ax=axs[3]; ax.axhline(0,color=INK,lw=0.5); ax.axvline(0.6,color='#8a8882',lw=0.7,ls=':')
ax.plot(AL,dev(O,'RF'),'-',color=INK,marker='o',ms=3.3,lw=1.1,mfc='white',mew=0.8,label='extrapolated (primary)')
for M,col in zip((1000,2000,4000,6000),('#9ecae1','#6baed6','#3182bd','#08519c')):
    B=pd.read_csv(f'rep/cv_mz12b{M}_alpha_sets.csv'); ax.plot(AL,dev(B,'RF'),'-',color=col,marker='o',ms=3.0,lw=1.1,)
ax.set_title('(d)  Rockfall, Muzaffarabad',loc='left',fontsize=7.8,fontweight='bold'); ax.set_ylim(-0.012,0.041)
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([],[],color=INK,marker='o',ms=3.3,lw=1.1,mfc='white',mew=0.8,label='extrapolated (primary)'),Line2D([],[],color='#3182bd',marker='o',ms=3.0,lw=1.1,label='real terrain: 1, 2, 4, 6 km\n(light to dark)')],fontsize=5.8,frameon=False,loc='upper right',handlelength=1.8,labelspacing=0.3,borderaxespad=0.1)
for ax in axs:
    ax.set_xticks(AL); ax.set_xticklabels(['0.4','','0.6','','0.8','','1.0']); ax.set_xlabel('Fractional order α'); ax.tick_params(labelsize=6.6,length=2.5)
    for s in ('top','right'): ax.spines[s].set_visible(False)
h,l=axs[1].get_legend_handles_labels(); fig.legend(h,l,ncol=6,fontsize=6.2,frameon=False,loc='lower center',bbox_to_anchor=(0.5,-0.16),handlelength=2.0,columnspacing=1.0)
for e in ('png','pdf','svg'): fig.savefig(f'outputs/figures/Fig10_order_stability.{e}',bbox_inches='tight',pad_inches=0.04)
