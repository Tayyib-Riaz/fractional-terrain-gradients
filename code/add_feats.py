import sys,numpy as np; sys.path.insert(0,'code'); import fops as F
tag=sys.argv[1]; mode=sys.argv[2] if len(sys.argv)>2 else 'dev'
d=np.load(f'rep/{tag}_stack.npz'); z=d['elevation'].astype(float); h=float(d['h']); valid=np.isfinite(z)
out={}
AL=(0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0,1.25,1.5)
for a,g in F.riesz_grad(z,h,AL,valid=valid).items(): out[f'rgrad_{a}']=g.astype(np.float32)
if mode=='dev':
    for ell in (125,250,500,1000,2000,4000):
        for a,g in F.tempered_grad(z,h,(0.5,0.6,0.7,0.8,0.9),ell,valid=valid).items(): out[f'tgrad_{a}_{ell}']=g.astype(np.float32)
np.savez_compressed(f'rep/{tag}_v3.npz',**out); print(tag,len(out),'features')
