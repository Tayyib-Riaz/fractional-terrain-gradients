import sys,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0,'code'); import fops as F
from scipy.ndimage import gaussian_filter,distance_transform_edt,map_coordinates
from matplotlib.colors import ListedColormap
from matplotlib.gridspec import GridSpec
import matplotlib.patheffects as pe
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.5,'axes.linewidth':0.6,'savefig.dpi':600})
INK='#1d1d1b'; GR='#8a8882'; CONV='#1d6fa8'; TC={'RF':'#2a78d6','Slide':'#1baf7a','DF':'#eb6834'}
d=np.load('rep/mz12_stack.npz'); z=d['elevation'].astype(float); mask=d['mask']; h=12.5; H,W=mask.shape
import pickle; polys=pickle.load(open('rep/mz12_polys.pkl','rb')); lt=np.zeros(H*W,np.int8)
for p in polys:
    if p['type'] in TC: lt[p['cells']]={'RF':1,'Slide':2,'DF':3}[p['type']]
lt=lt.reshape(H,W)
AL=(0.4,0.6,1.0,1.5); G=F.riesz_grad(z,h,AL,valid=np.isfinite(z))
idx=distance_transform_edt(~np.isfinite(z),return_distances=False,return_indices=True); zf=z[tuple(idx)]
gy,gx=np.gradient(gaussian_filter(zf,100/h),h); SS=np.where(np.isfinite(z),np.hypot(gx,gy),np.nan)
def hs(zz,az=315,alt=40):
    gy,gx=np.gradient(zz,h); sl=np.arctan(1.6*np.hypot(gx,gy)); asp=np.arctan2(-gx,gy); a=np.radians(az); e=np.radians(alt); return np.clip(np.sin(e)*np.cos(sl)+np.cos(e)*np.sin(sl)*np.cos(a-asp),0,1)
n=320; rs,cs=181,238; win=(slice(rs,rs+n),slice(cs,cs+n))
# transect: diagonal across the window
t=np.linspace(0,1,400); tr=rs+20+t*(n-40); tc=cs+20+t*(n-40); dist=np.hypot(tr-tr[0],tc-tc[0])*h
def samp(a): return map_coordinates(np.where(np.isfinite(a),a,np.nan),[tr,tc],order=1)
fig=plt.figure(figsize=(7.2,4.3))
FW,FH=7.2,4.3; mw=1.26; mg=0.07; mx0=0.55; mh=mw; mapY=FH-0.22-mh
def MAP(j): return fig.add_axes([(mx0+j*(mw+mg))/FW,mapY/FH,mw/FW,mh/FH])
TOP=mapY-0.42
# ---- top row maps
hsw=hs(zf)[win]; ax=MAP(0); ax.imshow(np.dstack([0.35+0.65*hsw]*3),interpolation='bilinear')
ax.imshow(np.ma.masked_where(lt[win]==0,lt[win]),cmap=ListedColormap([TC['RF'],TC['Slide'],TC['DF']]),vmin=0.5,vmax=3.5,interpolation='nearest')
ax.plot([tc[0]-cs,tc[-1]-cs],[tr[0]-rs,tr[-1]-rs],color='white',lw=1.6); ax.plot([tc[0]-cs,tc[-1]-cs],[tr[0]-rs,tr[-1]-rs],color=INK,lw=0.8)
for xx,yy,tt in ((tc[0]-cs+18,tr[0]-rs+2,'A'),(tc[-1]-cs-18,tr[-1]-rs-2,"A'")): ax.text(xx,yy,tt,fontsize=7,fontweight='bold',ha='center',va='center',path_effects=[pe.withStroke(linewidth=2,foreground='white')])
ax.plot([12,12+1000/h],[n-14,n-14],color=INK,lw=2); ax.text(12+500/h,n-20,'1 km',fontsize=6,ha='center')
ax.set_xticks([]); ax.set_yticks([]); ax.set_title('(a)',fontsize=8,fontweight='bold',loc='left',pad=3)
for j,(g,tt,c) in enumerate(((G[0.4],'(b)',INK),(G[0.6],'(c)',INK),(G[1.0],'(d)',INK),(SS,'(e)',CONV))):
    ax=MAP(j+1); gw=np.where(mask,g,np.nan)[win]; lo,hi=np.nanpercentile(gw,[2,98]); ax.imshow(gw,cmap='magma',vmin=lo,vmax=hi,interpolation='nearest')
    ax.contour(lt[win]>0,levels=[0.5],colors=['#7fe3ff'],linewidths=0.4); ax.plot([tc[0]-cs,tc[-1]-cs],[tr[0]-rs,tr[-1]-rs],color='white',lw=0.6,alpha=0.8)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(tt,fontsize=8,fontweight='bold',loc='left',pad=3,color=c)
    ax.text(0.97,0.03,{'(b)':'α = 0.4','(c)':'α = 0.6','(d)':'α = 1','(e)':'σ = 100 m'}[tt],transform=ax.transAxes,fontsize=6.4,ha='right',va='bottom',color='white',fontweight='bold',path_effects=[pe.withStroke(linewidth=1.5,foreground='black')])
    for s_ in ax.spines.values(): s_.set_color(c); s_.set_linewidth(0.6 if c==INK else 1.0)
# ---- transect
ax=fig.add_axes([0.55/FW,0.42/FH,4.15/FW,(TOP-0.42)/FH]); ze=samp(zf); zs=(ze-ze.min())/(ze.max()-ze.min())*0.9-0.05
ax.fill_between(dist,-0.1,zs,color='#ebe8e1',lw=0,label='terrain profile'); ax.plot(dist,zs,color='#b9b4a6',lw=0.7)
COLS={0.4:'#7b2cbf',0.6:'#d7263d',1.0:INK,1.5:'#e39b1c'}
for a in (0.4,0.6,1.0):
    v=samp(G[a]); v=(v-np.nanpercentile(v,2))/(np.nanpercentile(v,98)-np.nanpercentile(v,2)); ax.plot(dist,v,color=COLS[a],lw=1.1 if a!=1.0 else 0.8,label=f'α = {a:g}'+(' (slope)' if a==1 else ''))
v=samp(SS); v=(v-np.nanpercentile(v,2))/(np.nanpercentile(v,98)-np.nanpercentile(v,2)); ax.plot(dist,v,color=CONV,lw=1.3,ls='--',label='slope, σ = 100 m')
ls_=samp((lt>0).astype(float))>0.5
for s0,s1 in zip(np.flatnonzero(np.diff(ls_.astype(int))==1),np.flatnonzero(np.diff(ls_.astype(int))==-1)): ax.axvspan(dist[s0],dist[s1],color='#7fe3ff',alpha=0.35,lw=0)
ax.set_xlim(0,dist[-1]); ax.set_ylim(-0.1,1.42); ax.set_yticks([0,0.5,1]); ax.set_xlabel("distance along A–A' (m)",fontsize=7); ax.set_ylabel('attribute (2–98 % scaled)',fontsize=7); ax.tick_params(labelsize=6.4,length=2)
ax.legend(frameon=False,fontsize=5.8,ncol=5,loc='upper left',columnspacing=1.0,handlelength=1.5,bbox_to_anchor=(0,1.03)); ax.set_title('(f)',fontsize=8,fontweight='bold',loc='left',pad=3)
for s_ in ('top','right'): ax.spines[s_].set_visible(False)
# ---- kernel weights
ax=fig.add_axes([5.45/FW,0.42/FH,1.68/FW,(TOP-0.42)/FH]); r=np.logspace(np.log10(12.5),np.log10(5000),200)
for a in (0.4,0.6,0.8):
    w=r**-(1+a); w/=w[np.argmin(abs(r-100))]; ax.plot(r,w,color=COLS.get(a,'#2a9d8f'),lw=1.2,label=f'power law, α = {a}')
for sg,ls in ((50,':'),(100,'--'),(250,'-.')):
    w=np.exp(-r**2/(2*sg**2)); w/=w[np.argmin(abs(r-100))]; ax.plot(r,w,color=CONV,lw=1.1,ls=ls,label=f'Gaussian, σ = {sg} m')
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_ylim(1e-5,3e3); ax.set_xlim(12.5,5000); ax.set_xlabel('distance from the cell (m)',fontsize=7); ax.set_ylabel('relative weight',fontsize=7); ax.tick_params(labelsize=6.4,length=2)
ax.legend(frameon=False,fontsize=5.4,loc='upper right',handlelength=1.8,labelspacing=0.25,borderaxespad=0.2); ax.set_title('(g)',fontsize=8,fontweight='bold',loc='left',pad=3)
for s_ in ('top','right'): ax.spines[s_].set_visible(False)
fig.savefig('outputs/figures/Fig3_family.png',bbox_inches='tight',pad_inches=0.03); fig.savefig('outputs/figures/Fig3_family.pdf',bbox_inches='tight',pad_inches=0.03); print('ok')
