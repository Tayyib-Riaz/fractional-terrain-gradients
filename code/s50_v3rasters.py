import sys,numpy as np; sys.path.insert(0,'code'); import fops as F
d=__import__('mzdata').load(); names=list(d['names']); S=d['stack']; mask=d['mask']
z=S[names.index('elevation')].astype(float); out={}
for a,g in F.riesz_grad(z,12.5,(0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0,1.25,1.5),valid=mask).items(): out[f'rgrad_{a}']=g.astype(np.float32)
np.savez_compressed('v3/frac/frac_v3_rasters.npz',**out); print('ok',len(out))
