import sys,json,glob,numpy as np,pandas as pd,pickle,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0,'code'); import shp; from v4_lib import load,eff
from matplotlib.patches import Polygon
from matplotlib.patches import Rectangle,FancyArrowPatch,Circle
from matplotlib.colors import ListedColormap,LinearSegmentedColormap
from scipy.ndimage import binary_dilation,maximum_filter,distance_transform_edt
plt.rcParams.update({'font.family':'DejaVu Sans','savefig.dpi':300})
INK='#1d1d1b'; GR='#6b6b66'; ACC='#1f5f8b'; TC={'RF':'#2a78d6','Slide':'#1baf7a','DF':'#eb6834'}
HYP=LinearSegmentedColormap.from_list('hyp',['#f3f1ea','#dedacb','#c4beae','#a9a396','#8c877d','#f8f8f8'])
D=pd.read_csv('rep/cv_mz12_dev.csv'); P=pd.read_csv('rep/v4_pool.csv'); VER=json.load(open('outputs/verify_ops.json'))
q=P[(P.contrast=='G₀.₆ added to T9')&(P.type=='RF')&(P.set=='external')].iloc[0]
st=np.load('rep/mz12_stack.npz'); mask=st['mask']; H,W=mask.shape; el=st['elevation'].astype(float); V3=np.load('rep/mz12_v3.npz'); polys=pickle.load(open('rep/mz12_polys.pkl','rb'))
def hshade(z,hh,az=315,alt=40):
    zf=np.where(np.isfinite(z),z,np.nanmean(z)); gy,gx=np.gradient(zf,hh); sl=np.arctan(1.6*np.hypot(gx,gy)); asp=np.arctan2(-gx,gy); a=np.radians(az); e=np.radians(alt)
    return np.clip(np.sin(e)*np.cos(sl)+np.cos(e)*np.sin(sl)*np.cos(a-asp),0,1)
fig=plt.figure(figsize=(7.4,4.4)); ax=fig.add_axes([0,0,1,1]); XM,YM=148,88; ax.set_xlim(0,XM); ax.set_ylim(0,YM); ax.axis('off')
def A(x,y,w,h,frame=False):
    a=fig.add_axes([x/XM,y/YM,w/XM,h/YM]); a.set_xticks([]); a.set_yticks([]); a.patch.set_visible(False)
    for s_ in a.spines.values(): s_.set_visible(frame); s_.set_linewidth(0.5); s_.set_color('#888')
    return a
def T(x,y,s,c=INK,fs=6.4,w='normal',ha='center',va='center',**k): ax.text(x,y,s,ha=ha,va=va,fontsize=fs,color=c,fontweight=w,**k,zorder=6)
def head(x,y,n,t): ax.add_patch(Circle((x+2.0,y),1.9,fc=ACC,ec='none',zorder=4)); T(x+2.0,y,str(n),c='white',fs=6.6,w='bold'); T(x+5.0,y,t,fs=7.2,w='bold',ha='left')
def arrow(p0,p1,c='#555'): ax.add_patch(FancyArrowPatch(p0,p1,arrowstyle='simple,head_length=1.6,head_width=1.6,tail_width=0.45',mutation_scale=3,color=c,lw=0,zorder=5))
def cap(x,y,s): T(x,y,s,fs=6.2,c=INK)
# geometry: 3 columns x 3 rows of real panels
CX=[2,39,76,113]; CW=33; R1,R2=47,4; RH=32
# ---------------------------------------------------------------- 1 development data
x,y=CX[0],R1; head(x,y+RH+2.5,1,'Development region')
a=A(x+1,y+4,21,24); hsd=hshade(el,12.5); img=np.dstack([0.4+0.6*hsd]*3+[mask.astype(float)]); a.imshow(img,interpolation='bilinear')
pt=np.zeros(H*W,np.int8)
for p in polys:
    if p['type'] in TC: pt[p['cells']]={'RF':1,'Slide':2,'DF':3}[p['type']]
pt=maximum_filter(pt.reshape(H,W),3); a.imshow(np.ma.masked_where(pt==0,pt),cmap=ListedColormap([TC['RF'],TC['Slide'],TC['DF']]),vmin=0.5,vmax=3.5,interpolation='nearest')
a.plot([W*0.05,W*0.05+4000/12.5],[H*1.02]*2,color=INK,lw=1.2,clip_on=False); a.text(W*0.05+2000/12.5,H*1.06,'4 km',fontsize=5,ha='center',va='top')
for j,(t,l) in enumerate((('RF','rockfall'),('Slide','slide'),('DF','debris flow'))):
    ax.add_patch(Rectangle((x+23.5,y+24-j*3.0),1.6,1.6,fc=TC[t],ec='none')); T(x+25.8,y+24.8-j*3.0,l,fs=5.4,ha='left')
T(x+23.5,y+13,'Muzaffarabad\n12.5 m DEM\n274 landslides',fs=5.4,ha='left',va='top',c=GR,linespacing=1.3)
# ---------------------------------------------------------------- 2 operator family
x,y=CX[1],R1; head(x,y+RH+2.5,2,'Fractional gradient')
r0,c0,n=430,330,360
for i,al in enumerate((0.4,0.6,1.0)):
    g=V3[f'rgrad_{al}'].astype(float)[r0:r0+n,c0:c0+n]; mw=mask[r0:r0+n,c0:c0+n]; lo,hi=np.nanpercentile(g[mw],[2,98])
    a=A(x+0.5+i*10.9,y+14,10.4,10.4,frame=True); a.imshow(np.where(mw,np.clip((g-lo)/(hi-lo),0,1),np.nan),cmap='magma',interpolation='bilinear'); T(x+5.7+i*10.9,y+12.6,f'α = {al:g}'+(' (slope)' if al==1 else ''),fs=5.2,w='bold' if al==0.6 else 'normal')
T(x+CW/2,y+7.0,r'$G_\alpha=\left|\nabla(-\Delta)^{(\alpha-1)/2}z\right|$',fs=8.0,c=ACC)
# ---------------------------------------------------------------- 3 verification
x,y=CX[2],R1; head(x,y+RH+2.5,3,'Verification')
a=A(x+6,y+9,24,19); cn=np.array(VER['cone_new']); co=np.array(VER['cone_old']); azm=np.arange(8)*45
a.plot(azm,co/co.mean(),'s--',ms=2.2,color='#c0392b',lw=0.9,label='Weyl'); a.plot(azm,cn/cn.mean(),'o-',ms=2.2,color=ACC,lw=1.1,label='Riesz')
a.set_ylim(0.6,1.6); a.set_xlim(-10,325); a.set_xticks([0,90,180,270]); a.set_yticks([0.8,1.0,1.2]); a.tick_params(labelsize=5.4,length=1.5,pad=1)
for s_ in ('bottom','left'): a.spines[s_].set_visible(True)
a.set_xlabel('azimuth on a cone (°)',fontsize=5.4,labelpad=1); a.set_ylabel('G₀.₈ / mean',fontsize=5.4,labelpad=1); a.legend(fontsize=5.0,frameon=False,loc='upper left',handlelength=1.4,borderaxespad=0.2)
# ---------------------------------------------------------------- 4 order selection
x,y=CX[3],R1; head(x,y+RH+2.5,4,'Order selection')
a=A(x+6,y+9,26,19); AL=(0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0,1.25,1.5)
for t in ('RF','Slide','DF'):
    E=[eff(D,t,f'T9+r{al}') for al in AL]; mu=np.array([e['m'] for e in E]); ci=np.array([e['ci'] for e in E]); a.plot(AL,mu,'-o',ms=2.2,color=TC[t],lw=1.1)
a.axhline(0,color=INK,lw=0.5); a.axvline(0.6,color=INK,lw=0.8,ls=(0,(1,2))); a.set_xticks([0.3,0.6,1.0,1.5]); a.set_yticks([0,0.02]); a.tick_params(labelsize=5.6,length=1.5,pad=1); a.set_ylim(-0.006,0.034)
for s_ in ('bottom','left'): a.spines[s_].set_visible(True)
a.text(0.66,0.033,'α* = 0.6',fontsize=6,fontweight='bold',va='top'); a.set_xlabel('order α',fontsize=6,labelpad=1); a.set_ylabel('ΔAUC over T9',fontsize=6,labelpad=1)
# ---------------------------------------------------------------- 5 external regions
x,y=CX[0],R2; head(x,y+RH+2.5,5,'External regions')
a=A(x+0.5,y+15.5,32,15); fl,rec=shp.read_dbf(glob.glob('ne/lakes/*.dbf')[0]); R=shp.read_polys(glob.glob('ne/lakes/*.shp')[0]); NAMES=[n.rstrip('\x00').strip() for n in rec['NAME']]; HOST={'Pakistan','United States of America','Denmark','China'}
for nm,rings in zip(NAMES,R):
    for r in rings:
        if len(r)>2: a.add_patch(Polygon(r,closed=True,fc='#cf8d8d' if nm in HOST else '#e8e8e4',ec='#c4c4bf',lw=0.2))
a.set_xlim(-170,180); a.set_ylim(-57,80); a.set_aspect(1); a.set_facecolor('#e3eef6'); a.patch.set_visible(True)
SITES=[('nv30','nv30f','Neelum',74.2,34.7),('waR10','waR10f','Rainier',-121.8,46.9),('waT10','waT10f','Thurston',-122.9,47.1),('dkB','dkBf','Denmark',9.9,55.3),('wc','wc','Wenchuan',103.5,31.1)]
for k_,(tag,ftag,nm,lo_,la_) in enumerate(SITES): a.plot(lo_,la_,'o',ms=3.2,mfc=ACC,mec='white',mew=0.5,zorder=5)
a.plot(73.5,34.4,'D',ms=3.0,mfc='#c0392b',mec='white',mew=0.5,zorder=6)
a.annotate('Rainier, Thurston',(-122.3,47),xytext=(-150,14),textcoords='data',fontsize=4.6,ha='center',arrowprops=dict(arrowstyle='-',lw=0.4,color='#555'))
a.annotate('Denmark',(9.9,55.3),xytext=(-25,70),textcoords='data',fontsize=4.6,ha='center',arrowprops=dict(arrowstyle='-',lw=0.4,color='#555'))
a.annotate('Neelum',(74.2,34.7),xytext=(52,8),textcoords='data',fontsize=4.6,ha='center',arrowprops=dict(arrowstyle='-',lw=0.4,color='#555'))
a.annotate('Wenchuan',(103.5,31.1),xytext=(140,10),textcoords='data',fontsize=4.6,ha='center',arrowprops=dict(arrowstyle='-',lw=0.4,color='#555'))
a.text(73.5,42,'development',fontsize=4.4,color='#c0392b',ha='center',va='bottom')
for k_,(tag,ftag,nm,lo_,la_) in enumerate(SITES):
    s_=np.load(f'rep/{tag}_stack.npz'); mm=s_['mask']; hh=float(s_['h']); Hh,Ww=mm.shape; zz=np.load(f'rep/{ftag}_stack.npz')['elevation'].astype(float)
    lt=np.zeros(Hh*Ww,np.int8)
    for pp in pickle.load(open(f'rep/{tag}_polys.pkl','rb')):
        if pp['type'] in TC: lt[pp['cells']]={'RF':1,'Slide':2,'DF':3}[pp['type']]
    lt=lt.reshape(Hh,Ww); rows=np.flatnonzero(mm.any(1)); cols=np.flatnonzero(mm.any(0)); pd_=int(0.03*max(rows[-1]-rows[0],cols[-1]-cols[0]))
    r0_,r1_,c0_,c1_=max(0,rows[0]-pd_),rows[-1]+pd_,max(0,cols[0]-pd_),cols[-1]+pd_; zz=zz[r0_:r1_,c0_:c1_]; lt=lt[r0_:r1_,c0_:c1_]
    if tag=='wc': okz=np.isfinite(zz); idx=distance_transform_edt(~okz,return_distances=False,return_indices=True); zz=zz[tuple(idx)]
    kk=max(1,int(np.ceil(max(zz.shape)/200))); lt=maximum_filter(lt,size=max(3,kk*3))[::kk,::kk]; zz=zz[::kk,::kk]; ok=np.isfinite(zz)
    img=np.dstack([0.4+0.6*hshade(np.where(ok,zz,np.nanmin(zz)),hh*kk)]*3+[ok.astype(float)])
    Hh2,Ww2=ok.shape; sq=max(Hh2,Ww2); padI=np.zeros((sq,sq,4)); o0=(sq-Hh2)//2; o1=(sq-Ww2)//2; padI[o0:o0+Hh2,o1:o1+Ww2]=img; L2=np.zeros((sq,sq),np.int8); L2[o0:o0+Hh2,o1:o1+Ww2]=lt
    px=x+0.3+k_*6.6; a2=A(px,y+5.5,6.0,6.0,frame=True); a2.imshow(padI,interpolation='bilinear'); a2.imshow(np.ma.masked_where(L2==0,L2),cmap=ListedColormap([TC['RF'],TC['Slide'],TC['DF']]),vmin=0.5,vmax=3.5,interpolation='nearest')
    T(px+3,y+4.3,nm,fs=4.2,w='bold')
# ---------------------------------------------------------------- 6 spatial validation
x,y=CX[1],R2; head(x,y+RH+2.5,6,'Spatial block CV')
sN=np.load('rep/nv30_stack.npz'); mN=sN['mask']; HN,WN=mN.shape; zN=np.load('rep/nv30f_stack.npz')['elevation'].astype(float)
rows=np.flatnonzero(mN.any(1)); cols=np.flatnonzero(mN.any(0)); rc_,cc_=int(np.mean(np.nonzero(mN)[0])),int(np.mean(np.nonzero(mN)[1])); r0_,r1_,c0_,c1_=rc_-330,rc_+330,cc_-560,cc_+560
mN=mN[r0_:r1_,c0_:c1_]; zN=zN[r0_:r1_,c0_:c1_]; HN,WN=mN.shape; B=67  # 2 km blocks at 30 m
rr,cc=np.divmod(np.arange(HN*WN),WN); BLK=((rr+r0_)//B)*10000+((cc+c0_)//B); rng=np.random.default_rng(7); ub=np.unique(BLK[mN.ravel()]); rng.shuffle(ub); fold={b:i%5 for i,b in enumerate(ub)}
F=np.full(HN*WN,np.nan); mv=mN.ravel(); F[mv]=[fold[b] for b in BLK[mv]]; F=F.reshape(HN,WN)
test=(F==0); buf=binary_dilation(test,iterations=8)&~test&mN
okN=np.isfinite(zN); hsN=hshade(np.where(okN,zN,np.nanmin(zN)),30.0)
a=A(x+0.5,y+9.5,32,19); a.imshow(np.dstack([0.45+0.55*hsN]*3+[okN.astype(float)]),interpolation='bilinear',aspect='auto')
FC=ListedColormap(['#9ecae1','#fdd0a2','#c7e9c0','#dadaeb','#f4cccc']); a.imshow(np.ma.masked_where(~mN,F),cmap=FC,vmin=-0.5,vmax=4.5,alpha=0.55,interpolation='nearest',aspect='auto')
a.imshow(np.ma.masked_where(~test,np.ones_like(F)),cmap=ListedColormap([ACC]),alpha=0.75,interpolation='nearest',aspect='auto'); a.imshow(np.ma.masked_where(~buf,np.ones_like(F)),cmap=ListedColormap(['#f2c94c']),alpha=0.9,interpolation='nearest',aspect='auto')
for r_ in range((B-r0_%B)%B,HN,B): a.axhline(r_-0.5,color='white',lw=0.3)
for c_ in range((B-c0_%B)%B,WN,B): a.axvline(c_-0.5,color='white',lw=0.3)
a.set_xlim(0,WN); a.set_ylim(HN,0)
for s2 in a.spines.values(): s2.set_visible(True); s2.set_linewidth(0.4); s2.set_color('#999')
for j_,(c_,l) in enumerate(((ACC,'test'),('#f2c94c','buffer'),('#c7e9c0','train folds'))):
    ax.add_patch(Rectangle((x+1+j_*10.5,y+6.4),1.6,1.6,fc=c_,ec='none')); T(x+3.2+j_*10.5,y+7.2,l,fs=5.0,ha='left')
T(x+CW/2,y+3.6,'Neelum window · 2 km blocks · 5 folds',fs=5.0,c=GR)
# ---------------------------------------------------------------- 7 pooled effect
x,y=CX[2],R2; head(x,y+RH+2.5,7,'Pooled effect')
a=A(x+9,y+9,23,19); order=[('nv30','Neelum'),('waR10','Rainier'),('waT10','Thurston'),('dk','Denmark')]
for i,(r,nm) in enumerate(order):
    e=eff(load(r,'v3'),'RF','T9+G*'); a.errorbar(e['m'],-i,xerr=e['ci'],fmt='o',ms=2.8,color=TC['RF'],elinewidth=0.9,capsize=1.6); a.text(-0.0135,-i,nm,fontsize=5.2,ha='right',va='center')
a.fill([q.lo,q.mu,q.hi,q.mu],[-4.6,-4.25,-4.6,-4.95],color=INK,lw=0); a.text(-0.0135,-4.6,'pooled',fontsize=5.2,ha='right',va='center',fontweight='bold')
a.axvline(0,color='#999',lw=0.6,ls=':'); a.set_xlim(-0.012,0.03); a.set_ylim(-5.5,0.7); a.set_xticks([0,0.01,0.02]); a.set_xticklabels(['0','0.01','0.02']); a.tick_params(labelsize=5.6,length=1.5,pad=1); a.spines['bottom'].set_visible(True)
a.set_xlabel('rockfall ΔAUC from G₀.₆',fontsize=5.4,labelpad=1)
# ---------------------------------------------------------------- 8 benchmark
x,y=CX[3],R2; head(x,y+RH+2.5,8,'Benchmark')
a=A(x+6,y+9,26,19); names=[('T9+G*','G₀.₆',TC['RF']),('T9+SSLOPE','smoothed slope','#d95f02'),('T9+RELIEF','local relief','#a6761d'),('T9+TPI','TPI','#7570b3')]
for j,(r,nm) in enumerate((('nv30','Neelum'),('waR10','Rainier'),('wc','Wenchuan'))):
    Dd=load(r,'v4'); t='RF' if r!='wc' else 'Slide'; vals=[eff(Dd,t,s_)['m'] for s_,_,_ in names]
    for i,(s_,lab,c_) in enumerate(names): a.bar(j*5+i,vals[i],color=c_,width=0.8,label=lab if j==0 else None)
    a.text(j*5+1.5,-0.004,nm,fontsize=5.2,ha='center',va='top')
a.axhline(0,color=INK,lw=0.5); a.set_xticks([]); a.set_yticks([0,0.02,0.04]); a.set_yticklabels(['0','0.02','0.04']); a.tick_params(labelsize=5.6,length=1.5,pad=1); a.set_ylim(-0.012,0.06); a.set_xlim(-0.8,13.8); a.spines['left'].set_visible(True)
a.set_ylabel('ΔAUC over T9',fontsize=5.4,labelpad=1); a.legend(fontsize=4.8,frameon=False,loc='upper left',ncol=2,handlelength=0.8,columnspacing=0.6,handletextpad=0.3,borderaxespad=0)
# ---------------------------------------------------------------- flow arrows
for r in (R1,R2):
    for i in range(3): arrow((CX[i]+CW+0.3,r+RH/2),(CX[i+1]-0.3,r+RH/2))
xs=CX[3]+CW/2; xe=CX[0]+CW/2; ym=R1-2.6
ax.plot([xs,xs,xe,xe],[R1+1.0,ym,ym,R2+RH+5.8],color='#555',lw=1.0,zorder=5); arrow((xe,R2+RH+5.9),(xe,R2+RH+4.2))
fig.savefig('outputs/figures/Fig2_workflow.png',bbox_inches='tight',pad_inches=0.04); fig.savefig('outputs/figures/Fig2_workflow.pdf',bbox_inches='tight',pad_inches=0.04); print('ok')
