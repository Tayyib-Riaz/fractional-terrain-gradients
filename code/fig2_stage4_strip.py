# Adds a fourth row (steps 9-12: benchmarks and stability analyses) below the workflow figure (Fig. 2).
import sys,glob,numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from PIL import Image
sys.path.insert(0,'code'); from v4_lib import load
base=Image.open(sys.argv[1]).convert('RGB'); Wp,Hp=base.size; Hs=int(Hp*0.47); DPI=300
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':5.6,'axes.linewidth':0.5})
fig=plt.figure(figsize=(Wp/DPI,Hs/DPI),dpi=DPI); BL='#1f5c8f'; INK='#1d1d1b'; GR='#555555'
cols=[60/2261,617/2261,1172/2261,1728/2261]; cw=0.205
ov=fig.add_axes([0,0,1,1]); ov.set_xlim(0,1); ov.set_ylim(0,1); ov.axis('off')
ov.plot([0.876,0.876,0.136,0.136],[1.0,0.955,0.955,0.905],color=GR,lw=0.9); ov.annotate('',xy=(0.136,0.885),xytext=(0.136,0.92),arrowprops=dict(arrowstyle='-|>',color=GR,lw=0.9,mutation_scale=7))
TIT=['Fixed or tuned','Order stability','Kernel shape','Real-terrain boundary']
for k,(x,t) in enumerate(zip(cols,TIT)):
    ov.add_patch(Circle((x+0.0125,0.80),0.0125*1.0,transform=None,fc=BL,ec='none')) if False else None
    ov.text(x+0.0125,0.80,str(9+k),ha='center',va='center',fontsize=6.6 if k==0 else 5.6,color='white',fontweight='bold',bbox=dict(boxstyle='circle,pad=0.42' if k==0 else 'circle,pad=0.36',fc=BL,ec='none'))
    ov.text(x+0.036,0.80,t,ha='left',va='center',fontsize=7.3,fontweight='bold',color=INK)
    if k<3: ov.annotate('',xy=(cols[k+1]-0.012,0.36),xytext=(cols[k+1]-0.03,0.36),arrowprops=dict(arrowstyle='-|>',color=GR,lw=0.9,mutation_scale=7))
def clean(ax):
    for s in ('top','right'): ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=5.4,length=2,pad=1.5)
# 9 tuning benefit
T=pd.read_csv('outputs/benchmarks/transfer_contrast_by_region.csv'); ax=fig.add_axes([cols[0]+0.045,0.17,cw-0.055,0.46])
v=[T[c].mean() for c in ('loss_frac','loss Smoothed slope','loss Local relief','loss TPI')]; ax.bar(range(4),v,0.62,color=['#2a78d6','#d55e00','#a6761d','#7570b3']); ax.axhline(0,color=INK,lw=0.5)
ax.set_xticks(range(4)); ax.set_xticklabels(['order\nα','smooth.\nslope','local\nrelief','TPI'],fontsize=5.2); ax.set_ylabel('tuned − fixed ΔAUC',fontsize=5.6,labelpad=1.5); ax.set_yticks([0,0.004,0.008]); clean(ax)
# 10 order stability
AL=[0.4,0.5,0.6,0.7,0.8,0.9,1.0]; ax=fig.add_axes([cols[1]+0.04,0.17,cw-0.05,0.46])
for r,col,lab in (('waR10','#d55e00','Rainier'),('nv30','#0072b2','Neelum')):
    A=pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'rep/v4_{r}_rf_fixed_alpha*.csv'))]).drop_duplicates(['run','type','set']); O=load(r,'v3'); b=A[(A.type=='Slide')&(A.set=='T9')].set_index('run').auc
    y=[((O[(O.type=='Slide')&(O.set=='T9+G1')] if a==1.0 else A[(A.type=='Slide')&(A.set==('T9+G*' if a==0.6 else f'T9+r{a}'))]).set_index('run').auc-b).mean() for a in AL]; ax.plot(AL,y,'-o',color=col,ms=2.2,lw=0.9,label=lab)
ax.axvline(0.6,color=INK,lw=0.6,ls=':'); ax.axhline(0,color=INK,lw=0.5); ax.set_xticks([0.4,0.6,0.8,1.0]); ax.set_xlabel('order α',fontsize=5.6,labelpad=1); ax.set_ylabel('slide ΔAUC over T9',fontsize=5.6,labelpad=1.5); ax.legend(fontsize=5.0,frameon=False,loc='upper right',handlelength=1.2,borderaxespad=0); clean(ax)
# 11 kernel shape
K=pd.read_csv('outputs/benchmarks/kernel_pooled.csv'); ax=fig.add_axes([cols[2]+0.045,0.17,cw-0.055,0.46]); w=0.26
for j,(c,col,lab) in enumerate((('G0.6 added to T9','#2a78d6','power law'),('Tempered 250 m added to T9','#6baed6','tempered 250 m'),('Matched Gaussian added to T9','#d55e00','Gaussian'))):
    ax.bar(np.arange(3)+(j-1)*w,[K[(K.contrast==c)&(K.type==t)].mu.iloc[0] for t in ('RF','Slide','DF')],w*0.92,color=col,label=lab)
ax.set_xticks(range(3)); ax.set_xticklabels(['rockfall','slide','flow'],fontsize=5.2); ax.set_ylabel('pooled ΔAUC over T9',fontsize=5.6,labelpad=1.5); ax.set_ylim(0,0.0135); ax.set_yticks([0,0.005,0.010]); ax.legend(fontsize=4.8,frameon=False,loc='upper right',handlelength=0.9,borderaxespad=0,labelspacing=0.2); clean(ax)
# 12 boundary
O=pd.read_csv('rep/cv_mz12_dev.csv'); B=pd.read_csv('rep/cv_mz12b6000_alpha_sets.csv'); ax=fig.add_axes([cols[3]+0.04,0.17,cw-0.05,0.46])
dev=lambda D:[(D[(D.type=='RF')&(D.set==f'T9+r{a}')].set_index('run').auc-D[(D.type=='RF')&(D.set=='T9')].set_index('run').auc).mean() for a in AL]
ax.plot(AL,dev(O),'-o',color=INK,ms=2.2,lw=0.9,mfc='white',mew=0.6,label='extrapolated'); ax.plot(AL,dev(B),'-o',color='#08519c',ms=2.2,lw=0.9,label='real terrain, 6 km')
ax.axvline(0.6,color=INK,lw=0.6,ls=':'); ax.axhline(0,color=INK,lw=0.5); ax.set_xticks([0.4,0.6,0.8,1.0]); ax.set_xlabel('order α',fontsize=5.6,labelpad=1); ax.set_ylabel('rockfall ΔAUC over T9',fontsize=5.6,labelpad=1.5); ax.legend(fontsize=4.8,frameon=False,loc='lower center',bbox_to_anchor=(0.5,0.98),ncol=2,handlelength=1.2,columnspacing=0.8,borderaxespad=0); clean(ax)
fig.savefig('/tmp/strip.png',dpi=DPI,facecolor='white'); st=Image.open('/tmp/strip.png').convert('RGB').resize((Wp,Hs))
# trim the empty bottom margin of the base figure, then stack
a=np.asarray(base); rows=np.where((a<250).any(axis=(1,2)))[0]; cut=min(Hp,rows.max()+40); out=Image.new('RGB',(Wp,cut+Hs),'white'); out.paste(base.crop((0,0,Wp,cut)),(0,0)); out.paste(st,(0,cut)); out.save(sys.argv[2]); print(out.size)
