import sys,numpy as np,json; sys.path.insert(0,'code'); import fops as F
from scipy.ndimage import rotate, map_coordinates
res={}
# ---------- T1/T2 constant & offset on real DEM
d=__import__('mzdata').load(); names=list(d['names']); S=d['stack']; mask=d['mask']; h=12.5
z=S[names.index('elevation')].astype(float)
A=(0.5,0.8,1.0,1.5)
c=F.riesz_grad(np.full_like(z,1500.),h,A,valid=mask)
g0=F.riesz_grad(z,h,A,valid=mask); g1=F.riesz_grad(z+1000,h,A,valid=mask)
res['constant_max']={a:float(np.nanmax(c[a])) for a in A}
res['offset_maxrel']={a:float(np.nanmax(np.abs(g1[a]-g0[a]))/np.nanmedian(g0[a])) for a in A}
gt=F.riesz_grad_trunc(np.full_like(z,1500.),h,0.8,1000,valid=mask); res['trunc_constant_max']=float(np.nanmax(gt))
gw=F.weyl_grad_old(np.full_like(z,1500.),h,(0.8,),valid=mask)[0.8]; res['old_weyl_constant_max']=float(gw[mask].max())
# old GL constant response
for K in (40,160): res[f'old_GL_K{K}_constant']=float(1500*F.gl_weights(0.75,K).sum()/h**0.75)
# alpha=1 equals gradient
gy,gx=np.gradient(np.where(mask,z,np.nan),h); gc=np.hypot(gx,gy); m=mask&np.isfinite(gc)
res['alpha1_vs_centraldiff_r']=float(np.corrcoef(g0[1.0][m],gc[m])[0,1]); res['alpha1_vs_centraldiff_medratio']=float(np.median(g0[1.0][m]/np.maximum(gc[m],1e-9)))
# ---------- T3 sinusoids on periodic grid, analytic |G| = A |k|^a |cos(k.x)|
n=512; h=12.5; L=n*h; yy,xx=np.mgrid[:n,:n]*h; Amp=10.
sin_err={}
for (mx,my) in ((8,0),(0,8),(6,8),(8,6),(20,15),(40,0)):
    k=np.array([mx,my])*2*np.pi/L; ph=k[0]*xx-k[1]*yy; zz=Amp*np.sin(ph); kk=np.hypot(*k)
    for a in (0.5,0.8,1.0,1.5):
        g=F.riesz_grad(zz,h,(a,),periodic=True)[a]; an=Amp*kk**a*np.abs(np.cos(ph))
        sin_err[f'{mx},{my},a{a}']=float(np.sqrt(np.mean((g-an)**2))/np.sqrt(np.mean(an**2)))
res['sinusoid_spectral_relRMS_max']=max(sin_err.values()); res['sinusoid_detail']=sin_err
# truncated-kernel convergence in R and h  (wavelength 1000 m, alpha 0.5 and 0.8)
conv={}
for a in (0.5,0.8):
    for hh in (25.,12.5):
        nn=int(16000/hh); yy,xx=np.mgrid[:nn,:nn]*hh; LL=nn*hh; k=np.array([16,12])*2*np.pi/LL; ph=k[0]*xx-k[1]*yy; zz=Amp*np.sin(ph); kk=np.hypot(*k)
        an=Amp*kk**a*np.abs(np.cos(ph))
        for R in (250,500,1000,2000,4000):
            g=F.riesz_grad_trunc(zz,hh,a,R,periodic=True); conv[f'a{a}_h{hh}_R{R}']=float(np.sqrt(np.mean((g-an)**2))/np.sqrt(np.mean(an**2)))
res['trunc_conv']=conv; res['sin_wavelength_m']=float(2*np.pi/kk)
# ---------- T4 rotation: cone azimuth ratio, and DEM 90 deg / 30 deg rotation
n=512; h=12.5; y,x=np.mgrid[:n,:n]*h; cc=n*h/2; r=np.hypot(x-cc,y-cc); cone=np.maximum(0,2000-0.5*r); th=np.degrees(np.arctan2(y-cc,x-cc)); ring=(r>800)&(r<1200)
def octs(g): return [float(g[ring&(th>=a)&(th<a+45)].mean()) for a in range(-180,180,45)]
res['cone_new']=octs(F.riesz_grad(cone,h,(0.8,))[0.8]); res['cone_old']=octs(F.weyl_grad_old(cone,h,(0.8,))[0.8])
# DEM patch rotation
r0,c0=np.argwhere(mask).mean(0).astype(int); pz=np.nan_to_num(z[r0-300:r0+300,c0-300:c0+300]); pz=np.where(pz==0,np.nanmean(pz[pz>0]),pz)
for nm,fn in (('new',lambda q:F.riesz_grad(q,12.5,(0.8,))[0.8]),('old',lambda q:F.weyl_grad_old(q,12.5,(0.8,))[0.8])):
    a=fn(pz); b=np.rot90(fn(np.rot90(pz)),-1); ins=(slice(100,500),slice(100,500))
    res[f'rot90_{nm}_r']=float(np.corrcoef(a[ins].ravel(),b[ins].ravel())[0,1]); res[f'rot90_{nm}_relRMS']=float(np.sqrt(np.mean((a[ins]-b[ins])**2))/np.sqrt(np.mean(a[ins]**2)))
    pr=rotate(pz,30,reshape=False,order=3,mode='reflect'); br=rotate(fn(pr),-30,reshape=False,order=3,mode='reflect')
    res[f'rot30_{nm}_r']=float(np.corrcoef(a[ins].ravel(),br[ins].ravel())[0,1])
json.dump(res,open('outputs/verify_ops.json','w'),indent=1)
for k,v in res.items():
    if k not in ('sinusoid_detail','trunc_conv'): print(k,v)
print({k:round(v,4) for k,v in res['trunc_conv'].items()})
