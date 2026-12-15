import sys,numpy as np,pickle,time,collections
sys.path.insert(0,'code'); import shp, rio, rep_lib as L
from scipy.ndimage import binary_dilation, map_coordinates
from PIL import Image
Image.MAX_IMAGE_PIXELS=None
t0=time.time(); h=float(sys.argv[1]) if len(sys.argv)>1 else 30.0; tag='nv%d'%h
dem=np.array(Image.open('inv3/nvdem/dem neelum/dem_neelum.tif')).astype(np.float32); dem[dem<-1000]=np.nan
X0=376637.31898260594+6.25; Y0=3888254.412700549-6.25; Hs,Ws=dem.shape
f=h/12.5; Hn=int(Hs/f); Wn=int(Ws/f)
if f>1:
    rr,cc=np.mgrid[:Hn,:Wn]; rows=(rr+0.5)*f-0.5; cols=(cc+0.5)*f-0.5; bad=~np.isfinite(dem); dfill=np.where(bad,np.nanmean(dem),dem)
    z=map_coordinates(dfill,[rows,cols],order=1).astype(np.float32); ok=map_coordinates(bad.astype(np.float32),[rows,cols],order=1)<0.01; z[~ok]=np.nan; del dfill,rows,cols,rr,cc
else: z=dem
xs=X0-6.25+h/2+np.arange(Wn)*h; ys=Y0+6.25-h/2-np.arange(Hn)*h; H,W=z.shape; print(tag,z.shape,'%.0fs'%(time.time()-t0),flush=True)
fn='inv3/nv/neelum valley/Neelum_landslide_invent'; fl,r=shp.read_dbf(fn+'.dbf'); recs=shp.read_polys(fn+'.shp')
TM={'RF':'RF','DF':'DF','Translational':'Slide','Rotational':'Slide','Complex':'Complex','Snow Slide':'Snow'}
cells=L.rasterize(recs,xs,ys,lambda lon,lat: rio.utm(lon,lat,43))
polys=[dict(pid=i,type=TM[r['PopupInfo'][i]],cells=c) for i,c in enumerate(cells) if len(c)]
lab=np.zeros(H*W,bool)
for p in polys: lab[p['cells']]=True
lab=lab.reshape(H,W); valid=np.isfinite(z); mask=valid&binary_dilation(lab,iterations=int(750/h))
owner=np.full(H*W,-1); par=list(range(len(polys)))
def find(a):
    while par[a]!=a: par[a]=par[par[a]]; a=par[a]
    return a
for i,p in enumerate(polys):
    o=owner[p['cells']]
    for j in np.unique(o[o>=0]): par[find(j)]=find(i)
    owner[p['cells']]=i
for i,p in enumerate(polys): p['group']=find(i)
zc=np.where(valid&binary_dilation(lab,iterations=int(4000/h)),z,np.nan).astype(np.float64)
T=L.terrain(zc,h); print('terrain %.0fs'%(time.time()-t0),flush=True)
FR=L.frac_grad(zc,np.isfinite(zc),h,(0.5,0.6,0.7,0.75,0.8,0.9,1.25,1.5)); mask&=np.isfinite(zc)
np.savez_compressed(f'rep/{tag}_stack.npz',mask=mask,lab_any=lab.ravel(),X=xs,Y=ys,h=h,**T,**FR); pickle.dump(polys,open(f'rep/{tag}_polys.pkl','wb'))
M=mask.ravel(); print(tag,'kept',dict(collections.Counter(p['type'] for p in polys if M[p['cells']].any())),'of',dict(collections.Counter(p['type'] for p in polys)),'mask km2 %.0f'%(mask.sum()*h*h/1e6),'cover %.1f%%'%(100*(lab&mask).sum()/mask.sum()),'%.0fs'%(time.time()-t0),flush=True)
