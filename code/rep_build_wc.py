import sys,numpy as np,pickle,tifffile,time
sys.path.insert(0,'code'); import shp, rep_lib as L
from scipy.ndimage import binary_dilation
t0=time.time(); h=30.0
f='inv2/wc/Wenchuan, China/'
from PIL import Image; dem=np.array(Image.open(f+'DEM/DEM_wenchuan_lat_lon.tif')).astype(float); dem[dem==32767]=np.nan; dem[dem<-1000]=np.nan
sx,sy=0.00027750811009929496,0.0002777644096108046; lon_ul,lat_ul=103.33769742347397,31.404452025951056
z,xs,ys,lon0,lat0=L.resample_lonlat(dem,lon_ul,lat_ul,sx,sy,h); H,W=z.shape; print('grid',z.shape,'%.0fs'%(time.time()-t0),flush=True)
fl,r=shp.read_dbf(f+'wenchuan_2008.dbf'); recs=shp.read_polys(f+'wenchuan_2008.shp')
to_xy=lambda lon,lat: L.lonlat_to_xy(lon,lat,lon0,lat0)
cells=L.rasterize(recs,xs,ys,to_xy); print('rasterized %.0fs'%(time.time()-t0),flush=True)
TM={'s':'Slide','d':'DF','cd':'CD'}
polys=[dict(pid=i,type=TM[r['Type'][i]],cells=c,area=r['Area'][i]) for i,c in enumerate(cells) if len(c)]
lab=np.zeros(H*W,bool)
for p in polys: lab[p['cells']]=True
lab=lab.reshape(H,W)
mask=np.isfinite(z)&binary_dilation(lab,iterations=int(750/h))
# groups: polygons sharing any cell
owner=np.full(H*W,-1); par=list(range(len(polys)))
def find(a):
    while par[a]!=a: par[a]=par[par[a]]; a=par[a]
    return a
for i,p in enumerate(polys):
    o=owner[p['cells']]; 
    for j in np.unique(o[o>=0]): par[find(j)]=find(i)
    owner[p['cells']]=i
for i,p in enumerate(polys): p['group']=find(i)
T=L.terrain(z,h); print('terrain %.0fs'%(time.time()-t0),flush=True)
FR=L.frac_grad(z,np.isfinite(z),h,(0.5,0.6,0.7,0.75,0.8,0.85,0.9,1.0,1.25,1.5))
X,Y=np.meshgrid(xs,ys)
np.savez_compressed('rep/wc_stack.npz',mask=mask,lab_any=lab.ravel(),X=xs,Y=ys,h=h,**T,**FR)
pickle.dump(polys,open('rep/wc_polys.pkl','wb'))
import collections; print('polys by type',collections.Counter(p['type'] for p in polys),'groups',len({p['group'] for p in polys}),'mask km2 %.0f'%(mask.sum()*h*h/1e6),'landslide cover in mask %.1f%%'%(100*(lab&mask).sum()/mask.sum()),'%.0fs'%(time.time()-t0))
