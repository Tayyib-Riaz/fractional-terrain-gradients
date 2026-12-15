"""Conventional multiscale terrain attributes at the same six physical scales for every region."""
import sys,numpy as np; sys.path.insert(0,'code'); import fops as F
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter, uniform_filter, distance_transform_edt
tag=sys.argv[1]; d=np.load(f'rep/{tag}_stack.npz'); z=d['elevation'].astype(float); h=float(d['h']); valid=np.isfinite(z)
idx=distance_transform_edt(~valid,return_distances=False,return_indices=True); zf=z[tuple(idx)]
SC=(25,50,100,250,500,1000); out={}
for s in SC:
    zs=gaussian_filter(zf,s/h,mode='reflect'); gy,gx=np.gradient(zs,h); out[f'sslope_{s}']=np.hypot(gx,gy)
    n=max(3,int(2*round(s/h)+1)); out[f'relief_{s}']=maximum_filter(zf,n,mode='reflect')-minimum_filter(zf,n,mode='reflect')
    out[f'tpi_{s}']=zf-uniform_filter(zf,n,mode='reflect')
out={k:np.where(valid,v,np.nan).astype(np.float32) for k,v in out.items()}
try: old=dict(np.load(f'rep/{tag}_v3.npz'))
except FileNotFoundError: old={}
old.update(out); np.savez_compressed(f'rep/{tag}_v3.npz',**old); print(tag,'bench',len(out))
