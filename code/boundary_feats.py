# Boundary experiment: recompute the Riesz gradient in Muzaffarabad with real terrain around the study area.
# Usage: python3 code/boundary_feats.py <scene.dem.tif> <margin_m> [<margin_m> ...]
# Inside the study area the study DEM is kept; outside it, up to the margin, elevation comes from the
# ALOS PALSAR RTC scene co-registered to the study grid; beyond the margin the primary nearest-neighbour fill applies.
import sys,numpy as np,shutil; sys.path.insert(0,'code'); import fops as F, mzdata
from PIL import Image; Image.MAX_IMAGE_PIXELS=None
from scipy.ndimage import map_coordinates, distance_transform_edt
scene=sys.argv[1]; MARG=[int(m) for m in sys.argv[2:]]; h=12.5; PADM=max(MARG+[0]); pc=int(np.ceil(PADM/h))+8
S=np.load('rep/mz12_stack.npz'); z=S['elevation'].astype(float); mask=S['mask']; H,W=mask.shape
d=mzdata.load(); X,Y=d['X'],d['Y']
im=Image.open(scene); tp=im.tag_v2.get(33922); a=np.asarray(im).astype(float); a[a<=0]=np.nan; x0,y0=tp[3],tp[4]
Xe=X[0]+(np.arange(-pc,W+pc))*h; Ye=Y[0]-(np.arange(-pc,H+pc))*h
cc=(Xe-(x0+h/2))/h; rr=((y0-h/2)-Ye)/h; R,C=np.meshgrid(rr,cc,indexing='ij'); inner=(slice(pc,pc+H),slice(pc,pc+W))
# co-registration: shift (in cells) minimising the elevation difference inside the study area
best=None
for dy in np.arange(-1.5,1.51,0.25):
    for dx in np.arange(-1.5,1.51,0.25):
        s=map_coordinates(a,[R[inner]+dy,C[inner]+dx],order=1,mode='nearest'); e=(s-z)[mask]; v=(np.nanstd(e),dy,dx,np.nanmean(e))
        if best is None or v<best: best=v
sd,dy,dx,bias=best; print(f'co-registration shift rows {dy:+.2f} cols {dx:+.2f} cells; residual sd {sd:.2f} m, bias {bias:+.2f} m')
sc=map_coordinates(np.nan_to_num(a,nan=0.0),[R+dy,C+dx],order=1,mode='nearest')-bias
scok=map_coordinates(np.isfinite(a).astype(float),[R+dy,C+dx],order=1,mode='constant')>0.999
me=np.zeros(sc.shape,bool); me[inner]=mask; dist=distance_transform_edt(~me)*h
AL=(0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0,1.25,1.5); ref=dict(np.load('rep/mz12_v3.npz'))
for M in MARG:
    ze=np.full(sc.shape,np.nan); ring=(dist<=M)&~me&scok; ze[ring]=sc[ring]; zi=ze[inner]; zi[mask]=z[mask]; ze[inner]=zi
    valid=np.isfinite(ze); out={}
    for al,g in F.riesz_grad(ze,h,AL,valid=valid).items(): out[f'rgrad_{al}']=np.where(mask,g[inner],np.nan).astype(np.float32)
    tag=f'mz12b{M}'; np.savez_compressed(f'rep/{tag}_v3.npz',**out); shutil.copy('rep/mz12_stack.npz',f'rep/{tag}_stack.npz'); shutil.copy('rep/mz12_polys.pkl',f'rep/{tag}_polys.pkl')
    r=np.corrcoef(out['rgrad_0.6'][mask],ref['rgrad_0.6'][mask])[0,1]; dd=np.abs(out['rgrad_0.6'][mask]-ref['rgrad_0.6'][mask])
    print(f'margin {M} m: real terrain cells added {ring.sum()}, share of ring with data {ring.sum()/max(((dist<=M)&~me).sum(),1):.3f}; r(G0.6, primary) = {r:.4f}; max |diff| {dd.max():.2e}')
