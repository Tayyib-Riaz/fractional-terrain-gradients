# Note S1: share of slope variance (power x k^2) in wavelength bands between 25 and 400 m,
# from detrended, Hann-tapered 256 x 256 windows (all fully valid non-overlapping windows, spectra summed).
import sys,numpy as np,pandas as pd
from PIL import Image; Image.MAX_IMAGE_PIXELS=None
from scipy.ndimage import map_coordinates
sys.path.insert(0,'code'); import rep_lib as L
OUT=sys.argv[1] if len(sys.argv)>1 else 'outputs/benchmarks'
BANDS=[(25,40),(40,60),(60,100),(100,200),(200,400)]; N=256
def band_shares(z,h):
    acc=np.zeros(len(BANDS)); nwin=0
    ky=np.fft.fftfreq(N,d=h); KX,KY=np.meshgrid(ky,ky); K=np.hypot(KX,KY); lam=np.where(K>0,1/np.where(K>0,K,1),np.inf)
    win=np.outer(np.hanning(N),np.hanning(N)); yy,xx=np.mgrid[:N,:N]; A=np.c_[np.ones(N*N),xx.ravel(),yy.ravel()]
    for r in range(0,z.shape[0]-N+1,N):
        for c in range(0,z.shape[1]-N+1,N):
            w=z[r:r+N,c:c+N]
            if not np.isfinite(w).all() or np.ptp(w)<1: continue
            b=np.linalg.lstsq(A,w.ravel(),rcond=None)[0]; wd=(w.ravel()-A@b).reshape(N,N)*win
            P=np.abs(np.fft.fft2(wd))**2*K**2
            acc+=[P[(lam>=lo)&(lam<hi)].sum() for lo,hi in BANDS]; nwin+=1
    return 100*acc/acc.sum(),nwin
rows=[]
d=__import__('mzdata').load(); n=list(d['names']); z=d['stack'][n.index('elevation')].astype(float); z[~d['mask']]=np.nan
rows.append(('Muzaffarabad, ALOS PALSAR RTC DEM, 12.5 m grid',)+band_shares(z,12.5))
nv=np.array(Image.open('inv3/nvdem/dem neelum/dem_neelum.tif')).astype(float); nv[(nv<-1000)|(nv>9000)]=np.nan
rows.append(('Neelum Valley, ALOS PALSAR RTC DEM, 12.5 m grid',)+band_shares(nv,12.5))
im=Image.open('uploads/8c00055e-WA_Rainier_3DEP10.tif'); s=im.tag_v2[33550][0]; lon_ul,lat_ul=im.tag_v2[33922][3:5]
dem=np.array(im).astype(float); dem[dem<-100]=np.nan
zr,*_=L.resample_lonlat(dem,lon_ul,lat_ul,s,s,10.0)
rows.append(('Mount Rainier, 3DEP DEM, 10 m',)+band_shares(zr,10.0))
H,W=(zr.shape[0]//3)*3,(zr.shape[1]//3)*3; z30=zr[:H,:W].reshape(H//3,3,W//3,3).mean((1,3))
f=12.5/30; Hn,Wn=int(z30.shape[0]/f)-2,int(z30.shape[1]/f)-2; rr,cc=np.mgrid[:Hn,:Wn]
zf=np.where(np.isfinite(z30),z30,np.nanmean(z30)); z125=map_coordinates(zf,[(rr+0.5)*f-0.5,(cc+0.5)*f-0.5],order=1)
ok=map_coordinates(np.isfinite(z30).astype(float),[(rr+0.5)*f-0.5,(cc+0.5)*f-0.5],order=1)>0.999; z125[~ok]=np.nan
rows.append(('Mount Rainier lidar averaged to 30 m and resampled to 12.5 m',)+band_shares(z125,12.5))
T=pd.DataFrame([dict(DEM=r[0],**{f'{lo}-{hi} m':round(v,1) for (lo,hi),v in zip(BANDS,r[1])},windows=r[2]) for r in rows])
T.to_csv(f'{OUT}/noteS1_band_shares.csv',index=False); print(T.to_string())
