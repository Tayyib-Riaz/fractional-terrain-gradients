import sys,json,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0,'code'); import fops as F
from scipy.ndimage import gaussian_filter
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.5,'axes.linewidth':0.6,'savefig.dpi':600})
INK='#1d1d1b'; OLD='#c0392b'; NEW='#2a78d6'; GR='#8a8882'
d=np.load('rep/mz12_stack.npz'); z=d['elevation'].astype(float); mask=d['mask']; h=12.5; lab=d['lab_any'].reshape(mask.shape)
G=F.riesz_grad(z,h,(0.4,0.6,1.0,1.5),valid=np.isfinite(z))
from scipy.ndimage import distance_transform_edt
idx=distance_transform_edt(~np.isfinite(z),return_distances=False,return_indices=True); zf=z[tuple(idx)]
gy,gx=np.gradient(gaussian_filter(zf,100/h),h); SS=np.where(np.isfinite(z),np.hypot(gx,gy),np.nan)
r0,c0=np.argwhere(mask).mean(0).astype(int); win=(slice(r0-500,r0-280),slice(c0-60,c0+160))
P=[(G[0.4],'G, α = 0.4'),(G[0.6],'G, α = 0.6 (α*)'),(G[1.0],'G, α = 1 (slope)'),(G[1.5],'G, α = 1.5'),(SS,'Slope, σ = 100 m')]
fig,axs=plt.subplots(2,5,figsize=(7.2,3.75),gridspec_kw=dict(wspace=0.04,hspace=0.1,height_ratios=[1.22,1]))
for j,(g,t) in enumerate(P):
    lo,hi=np.nanpercentile(g[mask],[2,98])
    for i,sl in enumerate((np.s_[:,:],win)):
        ax=axs[i,j]; ax.imshow(np.where(mask,g,np.nan)[sl],cmap='magma',vmin=lo,vmax=hi,interpolation='nearest'); ax.set_xticks([]); ax.set_yticks([])
        if i==1: ax.contour(lab[sl].astype(float),levels=[0.5],colors=['#7fe3ff'],linewidths=0.45)
        for s_ in ax.spines.values(): s_.set_linewidth(0.5); s_.set_color('#1d6fa8' if j==4 else INK)
    axs[0,j].set_title(t,fontsize=7.3,fontweight='bold',color='#1d6fa8' if j==4 else INK,pad=3)
axs[0,0].text(-0.06,0.5,'Study area',transform=axs[0,0].transAxes,rotation=90,va='center',ha='right',fontsize=7.3)
axs[1,0].text(-0.06,0.5,'2.75 km window',transform=axs[1,0].transAxes,rotation=90,va='center',ha='right',fontsize=7.3)
import matplotlib as mpl
cax=fig.add_axes([0.36,0.05,0.3,0.022]); cb=fig.colorbar(mpl.cm.ScalarMappable(cmap='magma'),cax=cax,orientation='horizontal'); cb.set_ticks([0,1]); cb.set_ticklabels(['low','high']); cb.ax.tick_params(labelsize=6.8,length=0); cb.outline.set_linewidth(0.4)
cax.set_title('attribute value (per-panel 2–98% stretch)',fontsize=6.6,pad=2)
print('f3 skipped (see s82_fig3.py)')
# ---------- verification figure
V=json.load(open('outputs/verify_ops.json'))
fig=plt.figure(figsize=(7.2,5.2)); gs=fig.add_gridspec(2,2,hspace=0.5,wspace=0.3,left=0.09,right=0.98,top=0.94,bottom=0.09); axs=[None]*4
ax=fig.add_subplot(gs[0,0]); axs[0]=ax
# (a) G_0.8 on a symmetric cone: image of the Riesz result vs the Weyl pair, side by side, same stretch
nn=301; yy,xx=np.mgrid[:nn,:nn]-nn//2; rr=np.hypot(xx,yy)*h; cone=np.maximum(0,1500-0.3*rr)
Gn=F.riesz_grad(cone,h,(0.8,),valid=np.ones_like(cone,bool))[0.8]
try:
    Go=F.weyl_grad_old(cone,h,(0.8,))[0.8]
except Exception:
    Go=None
ring=(rr>300)&(rr<1500); vmax=np.nanpercentile(Gn[ring],99)
if Go is not None:
    img=np.concatenate([Gn/np.nanmean(Gn[ring]),Go/np.nanmean(Go[ring])],1); ax.imshow(np.where(np.concatenate([ring,ring],1),img,np.nan),cmap='RdBu_r',vmin=0.6,vmax=1.4,interpolation='nearest')
    ax.axvline(nn-0.5,color='white',lw=1.5); ax.text(nn/2,nn+14,'Riesz gradient',ha='center',va='top',fontsize=7,color=NEW,fontweight='bold'); ax.text(1.5*nn,nn+14,'one-sided Weyl pair',ha='center',va='top',fontsize=7,color=OLD,fontweight='bold')
    import matplotlib as mpl; cax=ax.inset_axes([0.3,-0.3,0.4,0.05]); cb=fig.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0.6,1.4),cmap='RdBu_r'),cax=cax,orientation='horizontal'); cb.set_ticks([0.6,1,1.4]); cb.ax.tick_params(labelsize=6,length=1.5); cb.outline.set_linewidth(0.4); cax.set_title('G₀.₈ ÷ ring mean',fontsize=6.4,pad=2)
ax.set_xticks([]); ax.set_yticks([]); [s_.set_visible(False) for s_ in ax.spines.values()]
ax.set_ylim(nn+40,-5); ax.set_title('(a)',loc='left',fontweight='bold',fontsize=8.5)
ax=fig.add_subplot(gs[0,1]); axs[1]=ax; labs=['GL\nK = 40','GL\nK = 160','Riesz\nspectral','Tempered\nℓ = 500 m','Riesz\ntruncated']
vals=[V['old_GL_K40_constant'],V['old_GL_K160_constant'],max(V['constant_max'].values()),4.7e-14,1e-16]
ax.bar(range(5),vals,color=[OLD,OLD,NEW,NEW,NEW],width=0.6); ax.set_yscale('log'); ax.set_ylim(1e-17,3000); ax.set_xticks(range(5)); ax.set_xticklabels(labs,fontsize=6.2)
ax.set_ylabel('Output on a flat 1500 m surface'); ax.text(4,4e-16,'exactly 0',ha='center',va='bottom',fontsize=6); ax.text(0.5,30,'respond to elevation',ha='center',va='bottom',fontsize=6,color=OLD)
ax.set_title('(b)',loc='left',fontweight='bold',fontsize=8.5)
# (c) analytic error vs wavelength
n=512; L=n*h; yy,xx=np.mgrid[:n,:n]*h; ax=fig.add_subplot(gs[1,0]); axs[2]=ax; ms=[2,4,8,16,32,64,128,192]
for a,c,ls in ((0.5,NEW,'-'),(1.0,NEW,'--'),(1.5,NEW,':')):
    e=[]
    for m in ms:
        k=2*np.pi*m/L; zz=10*np.sin(k*xx); g=F.riesz_grad(zz,h,(a,),periodic=True)[a]; an=10*k**a*np.abs(np.cos(k*xx)); e.append(max(np.sqrt(np.mean((g-an)**2))/np.sqrt(np.mean(an**2)),1e-16))
    ax.plot([L/m/h for m in ms],e,ls,marker='o',ms=2.8,color=c,lw=1.2,label=f'spectral, α = {a}')
e=[]
for m in ms:
    k=2*np.pi*m/L; zz=10*np.sin(k*xx); gx=np.gradient(zz,h,axis=1); an=10*k*np.abs(np.cos(k*xx)); e.append(np.sqrt(np.mean((np.abs(gx)-an)**2))/np.sqrt(np.mean(an**2)))
ax.plot([L/m/h for m in ms],e,'-s',ms=2.8,color=GR,lw=1.2,label='central difference, α = 1')
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('Wavelength / grid spacing'); ax.set_ylabel('Relative RMS error vs analytic'); ax.legend(frameon=False,fontsize=6,loc='center left',bbox_to_anchor=(0.02,0.5))
ax.set_title('(c)',loc='left',fontweight='bold',fontsize=8.5)
ax=fig.add_subplot(gs[1,1]); axs[3]=ax; import matplotlib.ticker as mt; Rs=[250,500,1000,2000,4000]
for a,ls in ((0.5,'-'),(0.8,'--')):
    ax.plot(Rs,[V['trunc_conv'][f'a{a}_h12.5_R{R}'] for R in Rs],ls,marker='o',ms=3,color=OLD,lw=1.2,label=f'hard cut-off, α = {a}')
    k=2*np.pi/800; el=np.array([125,250,500,1000,2000,4000,8000]); ax.plot(el,1-(k**2/(k**2+el**-2.0))**((1-a)/2),ls,marker='s',ms=3,color=NEW,lw=1.2,label=f'tempered, α = {a}')
ax.set_xscale('log'); ax.set_yscale('log'); ax.xaxis.set_major_locator(mt.FixedLocator([125,500,2000,8000])); ax.xaxis.set_major_formatter(mt.FixedFormatter(['125','500','2000','8000'])); ax.xaxis.set_minor_formatter(mt.NullFormatter())
ax.set_xlabel('Cut-off radius R or tempering length ℓ (m)'); ax.set_ylabel('Deviation from Riesz operator\n(800 m sinusoid)'); ax.legend(frameon=False,fontsize=6,loc='lower left')
ax.set_title('(d)',loc='left',fontweight='bold',fontsize=8.5)
for a in axs[1:]:
    for s_ in ('top','right'): a.spines[s_].set_visible(False)
    a.tick_params(labelsize=6.6)
fig.savefig('outputs/figures/Fig4_verification.png',bbox_inches='tight',pad_inches=0.04); fig.savefig('outputs/figures/Fig4_verification.pdf',bbox_inches='tight',pad_inches=0.04); fig.savefig('outputs/figures/Fig4_verification.svg',bbox_inches='tight',pad_inches=0.04); print('f4')
