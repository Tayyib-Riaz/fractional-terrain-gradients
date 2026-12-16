# Figure 7: median G0.6 against local slope for the lower, middle and upper thirds of gradient coherence (100 m)
import sys,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
B=sys.argv[1] if len(sys.argv)>1 else 'outputs/benchmarks'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.5,'axes.linewidth':0.6,'savefig.dpi':600})
C=pd.read_csv(f'{B}/coherence_curves.csv'); S=pd.read_csv(f'{B}/coherence_summary.csv'); INK='#1d1d1b'
ST={'low':('#9ecae1','o','least coherent third'),'middle':('#4292c6','s','middle third'),'high':('#08519c','^','most coherent third')}
fig,axs=plt.subplots(1,3,figsize=(7.0,2.4),sharey=True,gridspec_kw=dict(wspace=0.08))
for ax,(pn,r) in zip(axs,zip('abc',('Muzaffarabad','Neelum Valley','Mount Rainier'))):
    for k,(col,mk,lab) in ST.items():
        q=C[(C.region==r)&(C.coherence==k)].sort_values('slope'); ax.plot(q.slope,q.G,'-',color=col,marker=mk,ms=3.4,lw=1.2,label=lab)
    s=S[S.region==r].iloc[0]; ax.text(0.04,0.95,f'ρ = {s.rho:.2f}\nupper/lower = {s.ratio:.2f}',transform=ax.transAxes,fontsize=6.2,va='top',color=INK)
    ax.set_title(f'({pn})  {r}',loc='left',fontsize=7.8,fontweight='bold'); ax.set_xlabel('Local slope (°)'); ax.tick_params(labelsize=6.6,length=2.5)
    for sp in ('top','right'): ax.spines[sp].set_visible(False)
axs[0].set_ylabel('Median G$_{0.6}$ (m$^{0.4}$)'); h_,l_=axs[0].get_legend_handles_labels(); fig.legend(h_,l_,ncol=3,fontsize=6.4,frameon=False,loc='lower center',bbox_to_anchor=(0.5,-0.14),handlelength=2.0)
for e in ('png','pdf'): fig.savefig(f'outputs/figures/Fig7_coherence.{e}',bbox_inches='tight',pad_inches=0.04)
