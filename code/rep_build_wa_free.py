import sys,numpy as np,pickle,time,collections
sys.path.insert(0,'code'); import shp, rep_lib as L
from scipy.ndimage import binary_dilation
from PIL import Image
Image.MAX_IMAGE_PIXELS=None
U='uploads/'
tag,fn,h=sys.argv[1],sys.argv[2],float(sys.argv[3]); import os; FREE=os.environ.get('FREE','0')=='1'; AGG=int(os.environ.get('AGG','1'))
im=Image.open(U+fn); s=im.tag_v2[33550][0]; lon_ul,lat_ul=im.tag_v2[33922][3:5]
dem=np.array(im).astype(float); dem[dem<0]=0.0   # sea/no-data -> 0 m base level (coastal bluffs keep relief)
f='inv3/wa/washington/Washington'; fl,r=shp.read_dbf(f+'.dbf'); recs=shp.read_polys(f+'.shp')
Hg,Wg=dem.shape; lon1=lon_ul+Wg*s; lat1=lat_ul-Hg*s; t0=time.time()
idx=[i for i,rec in enumerate(recs) if rec and (lambda c:(lon_ul<=c[0]<=lon1 and lat1<=c[1]<=lat_ul))(np.vstack(rec).mean(0))]
print(tag,dem.shape,'polys in tile',len(idx),collections.Counter(r['Type'][i] for i in idx),flush=True)
z,xs,ys,lon0,lat0=L.resample_lonlat(dem,lon_ul,lat_ul,s,s,h/AGG)
if AGG>1:
    Hh,Ww=(z.shape[0]//AGG)*AGG,(z.shape[1]//AGG)*AGG; z=z[:Hh,:Ww].reshape(Hh//AGG,AGG,Ww//AGG,AGG).mean((1,3)); xs=xs[:Ww].reshape(-1,AGG).mean(1); ys=ys[:Hh].reshape(-1,AGG).mean(1)
H,W=z.shape
cells=L.rasterize([recs[i] for i in idx],xs,ys,lambda lon,lat: L.lonlat_to_xy(lon,lat,lon0,lat0))
TM={'fall':'RF','flow':'DF','slide':'Slide'}
polys=[dict(pid=i,type=TM[r['Type'][i]],cells=c,mov=r['MOV_TYPE'][i],src=r['FEAT_SRC'][i]) for i,c in zip(idx,cells) if len(c)]
lab=np.zeros(H*W,bool)
for p in polys: lab[p['cells']]=True
lab=lab.reshape(H,W); valid=np.isfinite(z); land=valid&(z>0.5); mask=(land|lab)&(binary_dilation(lab,iterations=int(750/h)) if not FREE else True)
owner=np.full(H*W,-1); par=list(range(len(polys)))
def find(a):
    while par[a]!=a: par[a]=par[par[a]]; a=par[a]
    return a
for i,p in enumerate(polys):
    o=owner[p['cells']]
    for j in np.unique(o[o>=0]): par[find(j)]=find(i)
    owner[p['cells']]=i
for i,p in enumerate(polys): p['group']=find(i)
zc=np.where(valid&(binary_dilation(lab,iterations=int(4000/h)) if not FREE else True),z,np.nan)
T=L.terrain(zc,h); FR={}; mask&=np.isfinite(zc)
np.savez_compressed(f'rep/{tag}_stack.npz',mask=mask,lab_any=lab.ravel(),X=xs,Y=ys,h=h,**T,**FR); pickle.dump(polys,open(f'rep/{tag}_polys.pkl','wb'))
M=mask.ravel(); print(tag,z.shape,'kept',dict(collections.Counter(p['type'] for p in polys if M[p['cells']].any())),'mask km2 %.0f'%(mask.sum()*h*h/1e6),'cover %.1f%%'%(100*(lab&mask).sum()/mask.sum()),'%.0fs'%(time.time()-t0),flush=True)
