import sys,numpy as np,pickle,time
sys.path.insert(0,'code'); import shp, rep_lib as L
from scipy.ndimage import binary_dilation
from PIL import Image
Image.MAX_IMAGE_PIXELS=None
U='uploads/'
TILES={'A':('e31dc333-DK_A_WestJutland.tif',8.0,57.05),'B':('5923d391-DK_B_SouthJutland.tif',9.4,55.8),'C':('da736566-DK_C_EastJutland.tif',9.4,56.55),'D':('aba5bff1-DK_D_Zealand.tif',11.4,56.3)}
f='inv2/dk/Denmark/Inventory/Denmark'; fl,r=shp.read_dbf(f+'.dbf'); recs=shp.read_polys(f+'.shp')
TM={'slide':'Slide','flow':'DF','spread':'Spread','fall':'RF'}; h=30.0; s=1/3600
for k,(fn,lon_ul,lat_ul) in TILES.items():
    t0=time.time(); dem=np.array(Image.open(U+fn)).astype(float); dem[dem==-9999]=0.0   # GLO-30 sea = 0 m: kept as base level so coastal cliffs retain their relief
    # landslides in tile
    Hg,Wg=dem.shape; lon1=lon_ul+Wg*s; lat1=lat_ul-Hg*s
    idx=[i for i,rec in enumerate(recs) if rec and (lambda c:(lon_ul<=c[0]<=lon1 and lat1<=c[1]<=lat_ul))(np.vstack(rec).mean(0))]
    # crop to landslide bbox + 4 km to keep grids small
    allp=np.vstack([np.vstack(recs[i]) for i in idx]); pad=4000/111000
    la0,la1=allp[:,1].min()-pad,allp[:,1].max()+pad; lo0,lo1=allp[:,0].min()-pad/np.cos(np.radians(56)),allp[:,0].max()+pad/np.cos(np.radians(56))
    r0=max(int((lat_ul-la1)/s),0); r1=min(int((lat_ul-la0)/s),Hg); c0=max(int((lo0-lon_ul)/s),0); c1=min(int((lo1-lon_ul)/s),Wg)
    sub=dem[r0:r1,c0:c1]; z,xs,ys,lon0,lat0=L.resample_lonlat(sub,lon_ul+c0*s,lat_ul-r0*s,s,s,h); H,W=z.shape
    to_xy=lambda lon,lat: L.lonlat_to_xy(lon,lat,lon0,lat0)
    cells=L.rasterize([recs[i] for i in idx],xs,ys,to_xy)
    polys=[dict(pid=int(r['id'][i]),type=TM[r['Type'][i]],cells=c,coast=r['Coast_land'][i]) for i,c in zip(idx,cells) if len(c)]
    lab=np.zeros(H*W,bool)
    for p in polys: lab[p['cells']]=True
    lab=lab.reshape(H,W); valid=np.isfinite(z); land=valid&(z>0.5); mask=(land|lab)&binary_dilation(lab,iterations=int(750/h))
    owner=np.full(H*W,-1); par=list(range(len(polys)))
    def find(a):
        while par[a]!=a: par[a]=par[par[a]]; a=par[a]
        return a
    for i,p in enumerate(polys):
        o=owner[p['cells']]
        for j in np.unique(o[o>=0]): par[find(j)]=find(i)
        owner[p['cells']]=i
    for i,p in enumerate(polys): p['group']=find(i)
    # restrict terrain computation to land within 4 km of landslides (upstream area truncated beyond)
    zc=np.where(valid&binary_dilation(lab,iterations=int(4000/h)),z,np.nan)
    T=L.terrain(zc,h); FR=L.frac_grad(zc,np.isfinite(zc),h,(0.5,0.6,0.7,0.75,0.8,0.9,1.25,1.5))
    mask&=np.isfinite(zc)
    np.savez_compressed(f'rep/dk{k}_stack.npz',mask=mask,lab_any=lab.ravel(),X=xs,Y=ys,h=h,**T,**FR); pickle.dump(polys,open(f'rep/dk{k}_polys.pkl','wb'))
    import collections; print(k,z.shape,collections.Counter(p['type'] for p in polys),'mask km2 %.0f'%(mask.sum()*h*h/1e6),'cover %.1f%%'%(100*(lab&mask).sum()/mask.sum()),'%.0fs'%(time.time()-t0),flush=True)
