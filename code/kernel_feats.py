# Kernel-shape features: tempered G0.6 (exponential tail cut beyond ell) and the Gaussian-smoothed slope
# best matched to G0.6 (max correlation inside the analysis mask; terrain only, no landslide labels).
import sys,json,numpy as np; sys.path.insert(0,'code'); import fops as F
from scipy.ndimage import gaussian_filter, distance_transform_edt
tag=sys.argv[1]; d=np.load(f'rep/{tag}_stack.npz'); z=d['elevation'].astype(float); h=float(d['h']); valid=np.isfinite(z); m=d['mask']&valid
out=dict(np.load(f'rep/{tag}_v3.npz')); g=out['rgrad_0.6']
for ell in (250,1000,4000): out[f'tgrad_0.6_{ell}']=F.tempered_grad(z,h,(0.6,),ell,valid=valid)[0.6].astype(np.float32)
idx=distance_transform_edt(~valid,return_distances=False,return_indices=True); zf=z[tuple(idx)]
SIG=(25,35,50,70,100,140,200,280,400,560,800); best=(-2,None,None); rs={}
for s in SIG:
    gy,gx=np.gradient(gaussian_filter(zf,s/h,mode='reflect'),h); ss=np.hypot(gx,gy); r=float(np.corrcoef(ss[m],g[m])[0,1]); rs[s]=round(r,4)
    if r>best[0]: best=(r,s,ss)
out['gmatch']=np.where(valid,best[2],np.nan).astype(np.float32)
rt={ell:round(float(np.corrcoef(out[f'tgrad_0.6_{ell}'][m],g[m])[0,1]),4) for ell in (250,1000,4000)}
np.savez_compressed(f'rep/{tag}_v3.npz',**out)
rec=dict(tag=tag,h=h,sigma_match=best[1],r_match=round(best[0],4),r_by_sigma=rs,r_tempered=rt); print(json.dumps(rec))
open('outputs/benchmarks/kernel_match.jsonl','a').write(json.dumps(rec)+'\n')
