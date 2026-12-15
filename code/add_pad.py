import sys,numpy as np; sys.path.insert(0,'code'); import fops as F
d=np.load('rep/mz12_stack.npz'); z=d['elevation'].astype(float); h=float(d['h']); valid=np.isfinite(z); out=dict(np.load('rep/mz12_v3.npz'))
for P in (256,512): out[f'rgrad_0.6_P{P}']=F.riesz_grad(z,h,(0.6,),valid=valid,P=P)[0.6].astype(np.float32)
zm=np.where(valid,z,np.nanmean(z)); g=F.riesz_grad(zm,h,(0.6,),valid=None,P=128)[0.6]; out['rgrad_0.6_meanfill']=np.where(valid,g,np.nan).astype(np.float32)
for ell,P in ((1000,128),(4000,128),(4000,512)): out[f'tgrad_0.6_{ell}_P{P}']=F.tempered_grad(z,h,(0.6,),ell,valid=valid,P=P)[0.6].astype(np.float32)
m=valid; b=out['rgrad_0.6'][m]
print({k:round(float(np.corrcoef(b,v[m])[0,1]),4) for k,v in out.items() if k.startswith(('rgrad_0.6_','tgrad_0.6_4000'))})
np.savez_compressed('rep/mz12_v3.npz',**out)
