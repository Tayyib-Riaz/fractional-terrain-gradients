import numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy.ndimage import binary_dilation
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.5,'savefig.dpi':500})
FC=['#8dd3c7','#ffe28a','#bebada','#fdb462','#b3de69']
fig,axs=plt.subplots(2,2,figsize=(7.2,6.4),gridspec_kw=dict(wspace=0.05,hspace=0.1,bottom=0.07,top=0.97))
for r,(tag,nm) in enumerate((('mz12','Muzaffarabad (12.5 m)'),('waR10','Mount Rainier (10 m)'))):
    d=np.load(f'rep/{tag}_stack.npz'); m=d['mask']; h=float(d['h']); H,W=m.shape; lab=d['lab_any'].reshape(H,W)
    Bk=int(round(2000/h)); rr,cc=np.mgrid[:H,:W]; BLK=(rr//Bk)*1000+(cc//Bk)
    rng0=np.random.default_rng(500); ub=np.unique(BLK[m]); rng0.shuffle(ub); fold={b:i%5 for i,b in enumerate(ub)}
    F=np.full((H,W),-1); 
    for b,i in fold.items(): F[BLK==b]=i
    F[~m]=-1; k=max(1,int(np.ceil(max(H,W)/900)))
    ax=axs[r,0]; ax.imshow(np.ma.masked_where(F<0,F)[::k,::k],cmap=ListedColormap(FC),vmin=-0.5,vmax=4.5,interpolation='nearest')
    ax.contour(lab[::k,::k].astype(float),levels=[0.5],colors=['k'],linewidths=0.3)
    ax.set_title(f'({"ac"[r]})  '+nm.split(' (')[0],loc='left',fontsize=8.5,fontweight='bold')
    test=(F==0); buf=binary_dilation(test,iterations=max(1,int(round(250/h))))&~test&m
    S=np.zeros((H,W),np.int8); S[m]=1; S[buf]=2; S[test]=3
    ax=axs[r,1]; ax.imshow(np.ma.masked_where(S==0,S)[::k,::k],cmap=ListedColormap(['#d9d9d9','#e15759','#4e79a7']),vmin=0.5,vmax=3.5,interpolation='nearest')
    ax.contour(lab[::k,::k].astype(float),levels=[0.5],colors=['k'],linewidths=0.3)
    ax.set_title(f'({"bd"[r]})',loc='left',fontsize=8.5,fontweight='bold')
    for a in axs[r]:
        a.set_xticks([]); a.set_yticks([]); Wd=W//k; L_=2 if tag=='mz12' else 10; px=L_*1000/h/k
        a.plot([0.05*Wd,0.05*Wd+px],[0.95*(H//k)]*2,color='k',lw=2,solid_capstyle='butt'); a.text(0.05*Wd+px/2,0.93*(H//k),f'{L_} km',ha='center',va='bottom',fontsize=6.5)
        a.annotate('N',xy=(0.93,0.93),xytext=(0.93,0.80),xycoords='axes fraction',ha='center',fontsize=7,fontweight='bold',arrowprops=dict(arrowstyle='-|>',color='k',lw=0.9))
h_=[Patch(color=c,label=f'fold {i+1}') for i,c in enumerate(FC)]+[Patch(color='#d9d9d9',label='training'),Patch(color='#e15759',label='buffer (excluded)'),Patch(color='#4e79a7',label='test'),Patch(fc='none',ec='k',label='landslides')]
fig.legend(handles=h_,loc='lower center',ncol=9,frameon=False,fontsize=6.2,bbox_to_anchor=(0.5,0.015),handlelength=1.1,columnspacing=0.8)
fig.savefig('outputs/figures/FigS1_folds.png',bbox_inches='tight',pad_inches=0.03); print('ok')
