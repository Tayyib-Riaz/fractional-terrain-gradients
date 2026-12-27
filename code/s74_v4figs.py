import sys,numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
sys.path.insert(0,'code'); from v4_lib import *
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.5,'axes.linewidth':0.6,'savefig.dpi':600})
TC={'RF':'#2a78d6','DF':'#eb6834','Slide':'#1baf7a','Spread':'#8e5bb5'}; INK='#1d1d1b'; GR='#8a8882'
RN={'mz12':'Muzaffarabad 12.5 m','nv30':'Neelum 30 m','waR10':'Mt Rainier 10 m','waT10':'Thurston 10 m','dk':'Denmark 30 m','wc':'Wenchuan 30 m'}
P=pd.read_csv('rep/v4_pool.csv')
def save(fig,name):
    fig.savefig(f'outputs/figures/{name}.png',bbox_inches='tight',pad_inches=0.04); fig.savefig(f'outputs/figures/{name}.pdf',bbox_inches='tight',pad_inches=0.04); fig.savefig(f'outputs/figures/{name}.svg',bbox_inches='tight',pad_inches=0.04)
def clean(ax):
    for s_ in ('top','right'): ax.spines[s_].set_visible(False)
    ax.tick_params(labelsize=6.6)
# ---- Fig 5 development
D=pd.read_csv('rep/cv_mz12_dev.csv'); M=pd.read_csv('rep/cv_mz12_mem.csv'); AL=(0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0,1.25,1.5)
fig,axs=plt.subplots(1,4,figsize=(7.4,2.5),sharey=True,gridspec_kw=dict(wspace=0.12,width_ratios=[1,1,1,1.05]))
for i,t in enumerate(('RF','Slide','DF')):
    ax=axs[i]
    for pre,ls,mk,mf in (('T9+r','-','o',TC[t]),('T7+r','--','s','white')):
        E=[eff(D,t,f'{pre}{a}') for a in AL]; mu=np.array([e['m'] for e in E]); se=np.array([e['se'] for e in E])
        if pre=='T9+r': ax.fill_between(AL,mu-se,mu+se,color=TC[t],alpha=0.15,lw=0)
        ax.plot(AL,mu,ls=ls,marker=mk,ms=3,color=TC[t],lw=1.2,mfc=mf,mew=0.9)
    ax.axhline(eff(D,t,'T7')['m'],color=GR,lw=0.8,ls=':'); ax.axhline(0,color=INK,lw=0.6); ax.axvline(0.6,color=INK,lw=0.7,ls=(0,(1,2)))
    ax.set_xticks([0.3,0.6,1.0,1.5]); ax.set_xlabel('Order α'); ax.set_title(f'({"abc"[i]})',loc='left',fontsize=8.5,fontweight='bold'); clean(ax)
    ax.text(0.97,0.95,NM[t],transform=ax.transAxes,ha='right',va='top',fontsize=7.4,fontweight='bold',color=TC[t])
    if i==0: ax.set_ylabel('ΔAUC vs. 9 terrain factors'); ax.text(0.63,0.034,'α* = 0.6',fontsize=6.4,va='top')
ax=axs[3]; ell=[125,250,500,1000,2000,4000]
for t in ('RF','Slide','DF'):
    E=[eff(M,t,f'T9+t0.6_{l}') for l in ell]+[eff(D,t,'T9+r0.6')]; mu=np.array([e['m'] for e in E]); se=np.array([e['se'] for e in E]); xx=ell+[16000]
    ax.plot(xx,mu,'-o',ms=3,color=TC[t],lw=1.2)
ax.set_xscale('log'); ax.set_xticks([125,500,2000,16000]); ax.set_xticklabels(['125','500','2000','∞']); ax.minorticks_off(); ax.axhline(0,color=INK,lw=0.6)
ax.set_xlabel('Tempering length ℓ (m)'); ax.set_title('(d)',loc='left',fontsize=8.5,fontweight='bold'); clean(ax); ax.text(0.97,0.95,'α = 0.6, tempered',transform=ax.transAxes,ha='right',va='top',fontsize=7.0,fontweight='bold')
for a_ in axs: a_.set_ylim(-0.022,0.045); a_.set_yticks([-0.02,0,0.02,0.04])
h=[Line2D([],[],color='#444',marker='o',ms=3,lw=1.2,label='added to 9 factors (band ± 1 SE)'),Line2D([],[],color='#444',marker='s',mfc='white',ms=3,lw=1.2,ls='--',label='replaces slope and curvature'),Line2D([],[],color=GR,ls=':',label='slope and curvature removed')]
fig.legend(handles=h,loc='lower center',ncol=3,frameon=False,fontsize=6.6,bbox_to_anchor=(0.5,-0.17),handlelength=1.8,columnspacing=1.4); save(fig,'FigS4_development')
# ---- Fig 6: matrix of effects (regions x types), colour = ΔAUC, text = value and CI
V3={r:load(r,'v3') for r in RN}
RS={'mz12':'Muzaffarabad\n(development)','nv30':'Neelum Valley','waR10':'Mount Rainier','waT10':'Thurston bluffs','dk':'Denmark','wc':'Wenchuan'}
order=['mz12','nv30','waR10','waT10','dk','wc']; TY=('RF','Slide','DF')
from matplotlib.colors import TwoSlopeNorm
fig,ax=plt.subplots(figsize=(7.2,3.6)); nrow=len(order)+1; ncol=3
Mx=np.full((nrow,ncol),np.nan); cmapM=plt.get_cmap('RdBu_r'); norm=TwoSlopeNorm(vcenter=0,vmin=-0.02,vmax=0.04)
for c,t in enumerate(TY):
    for r_,r in enumerate(order):
        Dd=V3[r]
        if t not in Dd.type.unique(): ax.text(c,r_,'not modelled',ha='center',va='center',fontsize=6.2,color='#999'); continue
        e=eff(Dd,t,'T9+G*'); b=Dd[(Dd.type==t)&(Dd.set=="T9")].auc.mean(); Mx[r_,c]=e['m']
        col=cmapM(norm(e['m'])); dark=0.299*col[0]+0.587*col[1]+0.114*col[2]<0.5; tc='white' if dark else INK
        ax.text(c,r_-0.14,f'{e["m"]:+.3f}',ha='center',va='center',fontsize=8,fontweight='bold',color=tc)
        ax.text(c,r_+0.2,f'({e["m"]-e["ci"]:+.3f}, {e["m"]+e["ci"]:+.3f})   AUC {b:.2f}',ha='center',va='center',fontsize=5.6,color=tc)
    q=P[(P.contrast=='G₀.₆ added to T9')&(P.type==t)&(P.set=='external')].iloc[0]; Mx[nrow-1,c]=q.mu
    col=cmapM(norm(q.mu)); tc=INK
    ax.text(c,nrow-1-0.14,f'{q.mu:+.3f}',ha='center',va='center',fontsize=8,fontweight='bold',color=tc)
    ax.text(c,nrow-1+0.2,f'({q.lo:+.3f}, {q.hi:+.3f})   k = {int(q.k)}',ha='center',va='center',fontsize=5.6,color=tc)
im=ax.imshow(Mx,cmap=cmapM,norm=norm,aspect='auto'); ax.set_xticks(range(ncol)); ax.set_xticklabels([{'RF':'Rockfall','Slide':'Slide','DF':'Flow'}[t] for t in TY],fontsize=8,fontweight='bold'); ax.xaxis.tick_top()
ax.set_yticks(range(nrow)); ax.set_yticklabels([RS[r] for r in order]+['Pooled, external\n(random effects)'],fontsize=7.2); ax.tick_params(length=0)
for k_ in range(nrow+1): ax.axhline(k_-0.5,color='white',lw=2)
for k_ in range(ncol+1): ax.axvline(k_-0.5,color='white',lw=2)
ax.axhline(0.5,color=INK,lw=0.8); ax.axhline(nrow-1.5,color=INK,lw=0.8)
for s_ in ax.spines.values(): s_.set_visible(False)
cb=fig.colorbar(im,ax=ax,fraction=0.03,pad=0.02); cb.set_label('ΔAUC when G₀.₆ is added to the nine terrain factors',fontsize=7); cb.ax.tick_params(labelsize=6.4); cb.set_ticks([-0.02,0,0.02,0.04]); cb.outline.set_linewidth(0.4)
save(fig,'Fig4_forest')
# ---- Fig 8: G0.6 against conventional attributes tuned inside the training folds (bars: 95% interval; pooled: HKSJ)
V4={r:load(r,'v4') for r in RN}
CONS=[('T9+SSLOPE','G₀.₆ minus smoothed slope','vs smoothed slope','#d55e00'),('T9+RELIEF','G₀.₆ minus local relief','vs local relief','#a6761d'),('T9+TPI','G₀.₆ minus TPI','vs TPI','#7570b3'),('C3','G₀.₆ added to T9 + C3','added to T9 + C3','#4d4d4d')]
XL={'mz12':'Muzaffarabad\n(dev.)','nv30':'Neelum\nValley','waR10':'Mount\nRainier','waT10':'Thurston\nbluffs','dk':'Denmark','wc':'Wenchuan'}
TYN={'RF':'Rockfall','Slide':'Slide','DF':'Flow'}; regs=list(order); nx=len(regs)+1; bw=0.185
fig,axs=plt.subplots(3,1,figsize=(7.4,5.4),sharex=True,gridspec_kw=dict(hspace=0.32))
for ax,(pn,t) in zip(axs,zip('abc',('RF','Slide','DF'))):
    ax.axhspan(-1,0,color='#f0f0ec',lw=0); ax.axhline(0,color=INK,lw=0.7)
    for x,r in enumerate(regs):
        Dd=V4[r]
        if t not in Dd.type.unique(): ax.text(x,-0.03,'not\nmodelled',ha='center',va='center',fontsize=6,color='#999'); continue
        for k,(b,cn,lab,col) in enumerate(CONS):
            e=eff(Dd,t,'T9+G*',b) if b!='C3' else eff(Dd,t,'T9+C3+G*','T9+C3')
            ax.bar(x+(k-1.5)*bw,e['m'],bw,color=col,yerr=e['ci'],error_kw=dict(lw=1.1,capsize=2.4,capthick=1.1,ecolor=INK))
    for k,(b,cn,lab,col) in enumerate(CONS):
        q=P[(P.contrast==cn)&(P.type==t)&(P.set=='external')].iloc[0]
        ax.bar(nx-1+(k-1.5)*bw,q.mu,bw,color=col,yerr=[[q.mu-q.lo],[q.hi-q.mu]],error_kw=dict(lw=1.1,capsize=2.4,capthick=1.1,ecolor=INK),label=lab if t=='RF' else None)
    ax.axvline(0.5,color='#aaa',lw=0.6,ls='--'); ax.axvline(nx-1.5,color='#aaa',lw=0.6,ls='--')
    ax.set_ylim(-0.062,0.072); ax.set_yticks([-0.04,-0.02,0,0.02,0.04,0.06]); ax.set_title(f'({pn})  {TYN[t]}',loc='left',fontsize=8,fontweight='bold',color=TC[t]); clean(ax)
axs[0].legend(ncol=4,fontsize=7.8,frameon=False,loc='upper right',handlelength=1.4,columnspacing=1.2); axs[0].text(-0.38,-0.055,'← conventional better',fontsize=6.2,color='#555')
axs[2].set_xticks(range(nx)); axs[2].set_xticklabels([XL[r] for r in regs]+['Pooled\n(external)'],fontsize=7.6); axs[2].set_xlim(-0.55,nx-0.45)
fig.supylabel('Paired ΔAUC (bars: 95% interval; pooled: HKSJ)',fontsize=8,x=0.03)
save(fig,'Fig6_benchmark')
# ---- Fig 8 robustness (two-panel, as before)
RES=[('waR10','waR10a30','Rainier'),('waT10','waT10a30','Thurston'),('mz12','mz30','Muzaffarabad')]
DOM=[('nv30','nv30f','Neelum'),('waR10','waR10f','Rainier'),('waT10','waT10f','Thurston'),('dk','dkf','Denmark')]
fig,axs=plt.subplots(1,2,figsize=(7.2,3.3),gridspec_kw=dict(wspace=0.35))
def LD(tag,fixed): return load(tag,'v3',fixed=fixed)
ax=axs[0]; xt=[]
for i,(a,b,nm) in enumerate(RES):
    for k,(tag,fx) in enumerate(((a,False),(b,True))):
        mk_='o' if k==0 else ('s' if a!='mz12' else 'D'); Dd=LD(tag,fx)
        for j,t in enumerate(('RF','Slide')):
            e=eff(Dd,t,'T9+G*'); x=i*3+k*1.1+j*0.35; ax.errorbar(x,e['m'],yerr=e['ci'],fmt=mk_,color=TC[t],mfc=TC[t] if k==0 else 'white',ms=4.2,elinewidth=0.9,capsize=1.8)
    xt.append((i*3+0.7,nm))
ax.set_xticks([x for x,_ in xt]); ax.set_xticklabels([n for _,n in xt],fontsize=7); ax.axhline(0,color=INK,lw=0.6); ax.set_ylabel('ΔAUC, G₀.₆ added to T9'); clean(ax)
ax.set_ylim(-0.04,0.085); ax.set_yticks([-0.04,-0.02,0,0.02,0.04,0.06])
ax.set_title('(a)',loc='left',fontsize=8.5,fontweight='bold')
ax.legend(handles=[Line2D([],[],marker='o',ls='',color='#444',ms=4.5,label='native grid'),Line2D([],[],marker='s',ls='',mfc='white',color='#444',ms=4.5,label='aggregated to 30 m'),Line2D([],[],marker='D',ls='',mfc='white',color='#444',ms=4.5,label='resampled to 30 m'),Line2D([],[],color=TC['RF'],lw=2,label='rockfall'),Line2D([],[],color=TC['Slide'],lw=2,label='slide')],frameon=False,fontsize=6.4,loc='upper left',ncol=2,columnspacing=0.8,handletextpad=0.4)
ax=axs[1]; xt=[]
for i,(a,b,nm) in enumerate(DOM):
    for k,(tag,fx) in enumerate(((a,False),(b,True))):
        Dd=LD(tag,fx)
        for j,(st,mk) in enumerate((('T9+G*','o'),('T9+G1','v'))):
            e=eff(Dd,'RF',st); x=i*3+k*1.1+j*0.35; ax.errorbar(x,e['m'],yerr=e['ci'],fmt=mk,color=TC['RF'] if j==0 else GR,mfc=(TC['RF'] if j==0 else GR) if k==0 else 'white',ms=4.2,elinewidth=0.9,capsize=1.8)
    xt.append((i*3+0.7,nm))
ax.set_xticks([x for x,_ in xt]); ax.set_xticklabels([n for _,n in xt],fontsize=7); ax.axhline(0,color=INK,lw=0.6); ax.set_ylabel('rockfall ΔAUC over T9'); clean(ax)
ax.set_ylim(-0.012,0.052); ax.set_yticks([0,0.01,0.02,0.03,0.04])
ax.set_title('(b)',loc='left',fontsize=8.5,fontweight='bold')
ax.legend(handles=[Line2D([],[],marker='o',ls='',color=TC['RF'],ms=3.8,label='G₀.₆'),Line2D([],[],marker='v',ls='',color=GR,ms=3.8,label='G₁ (α = 1)'),Line2D([],[],marker='o',ls='',color='#444',ms=3.8,label='primary domain'),Line2D([],[],marker='o',ls='',mfc='white',color='#444',ms=3.8,label='landslide-independent')],frameon=False,fontsize=6.4,loc='upper right',ncol=2,columnspacing=0.8,handletextpad=0.4)
save(fig,'Fig7_robustness'); print('figs ok')
