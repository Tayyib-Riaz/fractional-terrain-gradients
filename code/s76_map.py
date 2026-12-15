import sys,numpy as np,pickle,glob,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Patch, Rectangle, Polygon, ConnectionPatch
import json
from matplotlib.lines import Line2D
from scipy.ndimage import maximum_filter, uniform_filter
sys.path.insert(0,'code'); import shp
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.5,'axes.linewidth':0.6,'savefig.dpi':600})
TC={'RF':'#1f6fd1','Slide':'#0f9d58','DF':'#e8590c','Spread':'#8e44ad'}; INK='#1d1d1b'; DEV='#c0392b'; SEA='#cfe3f3'
HYPSO=LinearSegmentedColormap.from_list('hypso',['#f3f1ea','#dedacb','#c4beae','#a9a396','#8c877d','#f8f8f8'])
PAN=[('mz12','mz12','Muzaffarabad',None,1.0),('nv30','nv30f','Neelum Valley',None,1.0),('waR10','waR10f','Mount Rainier',None,1.0),
     ('waT10','waT10f','Thurston bluffs',3000,1.25),('dkB','dkBf','Denmark (tile B of 4)',8000,1.25),('wc','wc','Wenchuan',None,1.9)]
def hs(z,h,az=315,alt=40):
    gy,gx=np.gradient(z,h); sl=np.arctan(1.6*np.hypot(gx,gy)); asp=np.arctan2(-gx,gy); a=np.radians(az); e=np.radians(alt)
    return np.clip(np.sin(e)*np.cos(sl)+np.cos(e)*np.sin(sl)*np.cos(a-asp),0,1)
FW=7.2; X0=0.035; gx=0.015; TOTin=(0.93-2*gx)*FW
CR={}
for i,(tag,ftag,title,zoom,ASP) in enumerate(PAN):
    d=np.load(f'rep/{tag}_stack.npz'); m=d['mask']; H,Wd=m.shape
    rows=np.flatnonzero(m.any(1)); cols=np.flatnonzero(m.any(0)); pad=int((0.02 if tag=='wc' else 0.06)*max(rows[-1]-rows[0],cols[-1]-cols[0]))
    r0,r1,c0,c1=max(0,rows[0]-pad),min(H,rows[-1]+pad),max(0,cols[0]-pad),min(Wd,cols[-1]+pad); rc=(r0+r1)//2; cc=(c0+c1)//2
    nR,nC=r1-r0,c1-c0
    if nR/nC<ASP: nR=int(nC*ASP)
    else: nC=int(nR/ASP)
    nC=min(nC,Wd); F=int(0.13*nC)   # footer strip height in rows
    nR=max(min(nR,H),(r1-r0)+F)
    CA=int(np.clip(cc-nC//2,0,Wd-nC)); RA=int(np.clip(r1+F-nR,0,max(0,H-nR))) if nR<=H else r1+F-nR
    if RA+nR-F<r1: RA=r1+F-nR
    CR[tag]=(nR,nC,RA,CA,nR/nC)
# figure height from content (inches): world map + two panel rows + gaps + legend
LON=(-170,180); LAT=(-57,80); WWin=0.93*FW; WHin=WWin/((LON[1]-LON[0])/(LAT[1]-LAT[0]))
RHin=[TOTin/sum(1/CR[p[0]][4] for p in PAN[3*r:3*r+3]) for r in (0,1)]
FH=0.12+WHin+0.30+RHin[0]+0.30+RHin[1]+0.55; WH=WHin/FH; TOT=TOTin/FW
fig=plt.figure(figsize=(FW,FH))
# ---------------- world locator
axw=fig.add_axes([X0,1-0.08/FH-WH,0.93,WH])
fl,rec=shp.read_dbf(glob.glob('ne/lakes/*.dbf')[0]); R=shp.read_polys(glob.glob('ne/lakes/*.shp')[0])
NAMES=[n.rstrip('\x00').strip() for n in rec['NAME']]; HOST={'Pakistan','United States of America','Denmark','China'}
for nm,rings in zip(NAMES,R):
    for r in rings:
        if len(r)>2: axw.add_patch(Polygon(r,closed=True,fc='#cf8d8d' if nm in HOST else '#ececea',ec='#9d9d97',lw=0.3))
axw.set_xlim(*LON); axw.set_ylim(*LAT); axw.set_aspect(1.0); axw.set_xticks([]); axw.set_yticks([]); axw.set_facecolor(SEA)
for s_ in axw.spines.values(): s_.set_linewidth(0.6); s_.set_color('#888')
for nm,x,y,dx,dy in (('UNITED STATES',-99,37,0,0),('CHINA',108,35,0,0),('PAKISTAN',65.5,28.5,-14,-20),('DENMARK',10.2,56.0,-32,-14)):
    if dx or dy: axw.annotate(nm,(x,y),xytext=(dx,dy),textcoords='offset points',fontsize=7,fontweight='bold',color='#5e2323',ha='center',arrowprops=dict(arrowstyle='-',color='#555',lw=0.6))
    else: axw.text(x,y,nm,fontsize=7,fontweight='bold',color='#5e2323',ha='center',va='center')
for lab,lo,la,c,dx,dy in (('b  Muzaffarabad\nc  Neelum Valley',73.6,34.5,INK,30,-58),('d  Mount Rainier\ne  Thurston bluffs',-122.2,47.0,INK,34,26),('f  Denmark',9.9,56.3,INK,-48,16),('g  Wenchuan',103.5,31.1,INK,36,-16)):
    axw.plot(lo,la,'o',ms=7.5,mfc='#111',mec='white',mew=1.1,zorder=5)
    axw.annotate(lab,(lo,la),xytext=(dx,dy),textcoords='offset points',fontsize=7.2,fontweight='bold',color=c,ha='center',va='center',linespacing=1.3,bbox=dict(boxstyle='round,pad=0.3',fc='white',ec='#333',lw=0.7),arrowprops=dict(arrowstyle='-',color=c,lw=0.7),zorder=6)
axw.text(0.006,0.975,'(a)',transform=axw.transAxes,fontsize=8.5,fontweight='bold',va='top',ha='left',bbox=dict(fc='white',ec='none',pad=1.5))
# ---------------- region panels
ROW=[]; ytop=1-0.08/FH-WH-0.30/FH
for r in (0,1):
    a=[CR[p[0]][4] for p in PAN[3*r:3*r+3]]; Hr=TOT/((FH/FW)*sum(1/v for v in a)); Wr=[Hr*(FH/FW)/v for v in a]; ROW.append((ytop-Hr,Hr,Wr)); ytop=ytop-Hr-0.30/FH
for i,(tag,ftag,title,zoom,ASP) in enumerate(PAN):
    r=i//3; c=i%3; y,Hh,Wr=ROW[r]; x=X0+sum(Wr[:c])+c*gx; Wp=Wr[c]; ax=fig.add_axes([x,y,Wp,Hh])
    d=np.load(f'rep/{tag}_stack.npz'); f=np.load(f'rep/{ftag}_stack.npz'); h=float(d['h']); m=d['mask']; z=f['elevation'].astype(float); H,Wd=m.shape
    P=pickle.load(open(f'rep/{tag}_polys.pkl','rb')); lt=np.zeros(H*Wd,np.int8); code={'RF':1,'Slide':2,'DF':3,'Spread':4}
    for p in P:
        if p['type'] in code: lt[p['cells']]=code[p['type']]
    lt=lt.reshape(H,Wd); nR,nC,RA,CA,ASP=CR[tag]; n=nC
    def sq(a,fill):
        out=np.full((nR,nC),fill,dtype=a.dtype); ra,ca=RA,CA
        a0_,b0_=max(0,ra),max(0,ca); a1_,b1_=min(H,ra+nR),min(Wd,ca+nC); out[a0_-ra:a1_-ra,b0_-ca:b1_-ca]=a[a0_:a1_,b0_:b1_]; return out
    zz=sq(z,np.nan); L0=sq(lt,0); mm=sq(m,False); k=max(1,int(np.ceil(max(nR,nC)/800))); ok=np.isfinite(zz)
    if tag in ('wc','waT10'):
        from scipy.ndimage import distance_transform_edt
        idx=distance_transform_edt(~ok,return_distances=False,return_indices=True); zz=zz[tuple(idx)]; ok=np.isfinite(zz)
    zf=np.where(ok,zz,np.nanmin(zz))
    lo,hi=np.nanpercentile(zz,[1,99.5]); t=HYPSO(np.clip((zf-lo)/(hi-lo),0,1))[...,:3]; s=hs(zf,h)[...,None]
    img=t*(0.30+0.70*s); wat=(zf<=0.5)&ok
    if tag in ('waT10','dkB'): img[wat]=np.array([0.81,0.89,0.95])
    img=np.concatenate([img,ok[...,None].astype(float)],-1)[::k,::k]
    ax.imshow(img,interpolation='bilinear',extent=(0,img.shape[1],img.shape[0],0))
    grow=4 if tag in ('waT10','dkB') else 1; L=maximum_filter(L0,size=k*grow)[::k,::k] if k*grow>1 else L0
    cm=ListedColormap(['none',TC['RF'],TC['Slide'],TC['DF'],TC['Spread']]); ax.imshow(np.ma.masked_where(L==0,L),cmap=cm,vmin=-0.5,vmax=4.5,interpolation='nearest',extent=(0,L.shape[1],L.shape[0],0))
    ax.contour(mm[::k,::k].astype(float),levels=[0.5],colors=['#3a3a3a'],linewidths=0.3)
    ax.set_xlim(0,img.shape[1]); ax.set_ylim(img.shape[0],0); ax.set_xticks([]); ax.set_yticks([])
    for s_ in ax.spines.values(): s_.set_linewidth(0.6); s_.set_color(INK); s_.set_zorder(20)
    ax.set_title(f'({"bcdefg"[i]}) {title}',loc='left',fontsize=7.6,fontweight='bold',color=INK,pad=3)
    # footer strip: scale bar | N | elevation bar
    fh=0.13/ASP; ax.add_patch(Rectangle((0,0),1,fh,transform=ax.transAxes,fc='white',ec='none',alpha=1.0,zorder=5))
    wkm=nC*h/1000; Lk=max([v for v in (1,2,5,10,20,50) if v<=wkm/4] or [1]); fr=Lk/wkm
    ax.plot([0.04,0.04+fr],[0.045/ASP,0.045/ASP],transform=ax.transAxes,color=INK,lw=2.2,solid_capstyle='butt',zorder=6); ax.text(0.04+fr/2,0.065/ASP,f'{Lk} km',transform=ax.transAxes,ha='center',va='bottom',fontsize=6.4,zorder=6)
    ax.annotate('N',xy=(0.46,0.115/ASP),xytext=(0.46,0.035/ASP),xycoords='axes fraction',ha='center',va='center',fontsize=6.4,fontweight='bold',arrowprops=dict(arrowstyle='-|>',color=INK,lw=0.8),zorder=6)
    cb=ax.inset_axes([0.56,0.055/ASP,0.30,0.03/ASP]); cb.imshow(HYPSO(np.linspace(0,1,100))[None,:,:3],aspect='auto'); cb.set_yticks([]); cb.set_xticks([0,99]); cb.set_xticklabels([f'{max(lo,0):.0f}',f'{hi:.0f} m'],fontsize=6.4); cb.tick_params(length=1.5,pad=1)
    for s_ in cb.spines.values(): s_.set_linewidth(0.4)
    cb.set_title('elevation',fontsize=5.8,pad=1.5)
    if zoom:
        win=int(zoom/h); cen=np.zeros((nR,nC))
        for p in P:
            rr_,cc_=np.divmod(p['cells'],Wd); rr_=int(rr_.mean())-RA; cc_=int(cc_.mean())-CA
            if 0<=rr_<nR and 0<=cc_<nC: cen[rr_,cc_]+=1
        dens=uniform_filter(cen,size=win); dens[:win//2]=0; dens[-win//2:]=0; dens[:,:win//2]=0; dens[:,-win//2:]=0; dens[int(0.85*nR):]=0; dens[:int(0.5*nR),int(0.5*nC):]=0
        rr,cc2=np.unravel_index(np.argmax(dens),dens.shape); a0,b0=rr-win//2,cc2-win//2
        ia=ax.inset_axes([0.52,1-0.46/ASP-0.02,0.46,0.46/ASP]); zw=zf[a0:a0+win,b0:b0+win]; okw=ok[a0:a0+win,b0:b0+win]
        tw=HYPSO(np.clip((zw-lo)/(hi-lo),0,1))[...,:3]*(0.45+0.55*hs(zw,h)[...,None]); tw[(zw<=0.5)&okw]=np.array([0.81,0.89,0.95])
        ia.imshow(np.concatenate([tw,okw[...,None].astype(float)],-1),interpolation='bilinear'); Lw=L0[a0:a0+win,b0:b0+win]
        ia.imshow(np.ma.masked_where(Lw==0,Lw),cmap=cm,vmin=-0.5,vmax=4.5,interpolation='nearest'); ia.contour(mm[a0:a0+win,b0:b0+win].astype(float),levels=[0.5],colors=['#3a3a3a'],linewidths=0.35)
        ia.set_xticks([]); ia.set_yticks([]); [s_.set_linewidth(0.9) for s_ in ia.spines.values()]
        Lz=1 if zoom<=3000 else 2; frz=Lz*1000/zoom
        ia.add_patch(Rectangle((0.03,0.03),frz+0.06,0.16,transform=ia.transAxes,fc='white',ec='none',alpha=0.85,zorder=5))
        ia.plot([0.06,0.06+frz],[0.07,0.07],transform=ia.transAxes,color=INK,lw=2.0,solid_capstyle='butt',zorder=6); ia.text(0.06+frz/2,0.095,f'{Lz} km',transform=ia.transAxes,ha='center',va='bottom',fontsize=5.8,zorder=6)
        ax.add_patch(Rectangle((b0/k,a0/k),win/k,win/k,fill=False,ec=INK,lw=0.9,zorder=7))
        for (cx,cy),(ix,iy) in ((((b0+win)/k,a0/k),(0,1)),(((b0+win)/k,(a0+win)/k),(0,0))):
            ax.add_artist(ConnectionPatch(xyA=(cx,cy),coordsA=ax.transData,xyB=(ix,iy),coordsB=ia.transAxes,color=INK,lw=0.5,zorder=7))
    if tag=='dkB':   # locator of the four analysed Denmark tiles
        TL=json.load(open('rep/dk_tiles.json')); la=ax.inset_axes([0.66,0.17,0.32,0.30]); la.set_facecolor(SEA)
        for nm_,rings in zip(NAMES,R):
            if nm_ in ('Denmark','Germany','Sweden'):
                for r_ in rings: la.add_patch(Polygon(r_,closed=True,fc='#e4e2da',ec='#9d9d97',lw=0.3))
        for kk,v in TL.items():
            lo0,lo1,la0,la1=v['analysed']; la.add_patch(Rectangle((lo0,la0),lo1-lo0,la1-la0,fc=('#f6d35c' if kk=='B' else 'none'),alpha=0.55 if kk=='B' else 1,ec=INK,lw=0.8 if kk=='B' else 0.5,zorder=4))
            la.text((lo0+lo1)/2,(la0+la1)/2,kk,ha='center',va='center',fontsize=6,fontweight='bold',zorder=5)
        la.set_xlim(7.6,13.1); la.set_ylim(54.4,57.9); la.set_aspect(1/np.cos(np.radians(56))); la.set_xticks([]); la.set_yticks([]); [s_.set_linewidth(0.7) for s_ in la.spines.values()]
        la.text(0.03,0.97,'analysed tiles',transform=la.transAxes,fontsize=5.6,va='top',bbox=dict(fc='white',ec='none',alpha=0.8,pad=0.8))
h_=[Patch(color=TC[t],label=n_) for t,n_ in (('RF','Rockfall / fall'),('Slide','Slide'),('DF','Debris flow / flow'),('Spread','Spread'))]+[Patch(fc=SEA,ec='#999',lw=0.3,label='Sea')]
lg=fig.legend(handles=h_,loc='lower center',ncol=5,frameon=True,fontsize=8,bbox_to_anchor=(0.5,0.004),columnspacing=1.8,handlelength=1.6,handletextpad=0.6,borderpad=0.7); lg.get_frame().set_linewidth(0.5); lg.get_frame().set_edgecolor('#999')
fig.savefig('outputs/figures/Fig1_regions.png',pad_inches=0.04,bbox_inches='tight'); fig.savefig('outputs/figures/Fig1_regions.pdf',pad_inches=0.04,bbox_inches='tight'); print('ok')
