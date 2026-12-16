# Neelum boundary experiment: fractional gradient with real terrain beyond the district DEM and beyond the 4 km clip.
# Usage: python3 code/boundary_feats_nv.py <stack_dir> <scene1.dem.tif> [...]; writes rep/nv30b{4,8}_v3.npz (+ stack/polys copies)
import sys,glob,shutil,numpy as np; sys.path.insert(0,'code'); import fops as F
from PIL import Image; Image.MAX_IMAGE_PIXELS=None
from scipy.ndimage import map_coordinates, distance_transform_edt
SD=sys.argv[1]; scenes=sys.argv[2:]; h=30.0; PAD=int(8000/h)+4
S=np.load(f'{SD}/nv30_stack.npz'); mask=S['mask']; lab=S['lab_any'].reshape(mask.shape); z0=S['elevation'].astype(float); X,Y=S['X'],S['Y']; H,W=mask.shape
Xe=X[0]+np.arange(-PAD,W+PAD)*h; Ye=Y[0]-np.arange(-PAD,H+PAD)*h; inner=(slice(PAD,PAD+H),slice(PAD,PAD+W))
dn=Image.open('inv3/nvdem/dem neelum/dem_neelum.tif'); D=np.asarray(dn).astype(np.float32); D[(D<-1000)|(D>9000)|(D==0)]=np.nan; dx0,dy0=376637.31898260594,3888254.412700549
def samp(a,x0,y0,g,Xq,Yq,dy=0.0,dx=0.0):
    c=(Xq-(x0+g/2))/g+dx; r=((y0-g/2)-Yq)/g+dy; R,C=np.meshgrid(r,c,indexing='ij'); bad=~np.isfinite(a)
    v=map_coordinates(np.where(bad,0,a),[R,C],order=1,mode='constant',cval=0.0); ok=map_coordinates(bad.astype(np.float32),[R,C],order=1,mode='constant',cval=1.0)<0.01
    return np.where(ok,v,np.nan)
zd=samp(D,dx0,dy0,12.5,Xe,Ye)                      # district DEM on the extended 30 m grid
mos=np.full(zd.shape,np.nan); rng=np.random.default_rng(0)
for f in scenes:
    im=Image.open(f); tp=im.tag_v2.get(33922); a=np.asarray(im).astype(np.float32); a[a<=0]=np.nan; x0,y0=tp[3],tp[4]
    best=None                                      # co-register the scene to the district DEM on a coarse sample
    Xs=Xe[::7]; Ys=Ye[::7]; ref=zd[::7,::7]
    for dy in np.arange(-1.5,1.51,0.5):
        for dx in np.arange(-1.5,1.51,0.5):
            e=samp(a,x0,y0,12.5,Xs,Ys,dy,dx)-ref; e=e[np.isfinite(e)]
            if len(e)>2000 and (best is None or e.std()<best[0]): best=(e.std(),dy,dx,e.mean(),len(e))
    if best is None: sd,dy,dx,bias,n=np.nan,0.0,0.0,0.0,0
    else: sd,dy,dx,bias,n=best
    s=samp(a,x0,y0,12.5,Xe,Ye,dy,dx)-bias; new=np.isfinite(s)&~np.isfinite(mos); mos[new]=s[new]
    print(f'{f.split("/")[-1][:8]}: shift rows {dy:+.1f} cols {dx:+.1f}, residual sd {sd:.2f} m, bias {bias:+.2f} m, overlap samples {n}, cells used {new.sum()}',flush=True)
ze=np.where(np.isfinite(zd),zd,mos); labe=np.zeros(ze.shape,bool); labe[inner]=lab; dist=distance_transform_edt(~labe)*h
AL=(0.4,0.5,0.6,0.7,0.8,0.9,1.0); del D,mos,zd; ref=dict(np.load(f'{SD}/nv30_v3.npz')); prim=np.isfinite(z0)
for km in (4,8):
    valid=np.isfinite(ze)&(dist<=km*1000); zz=np.where(valid,ze,np.nan); out={}
    for al in AL: out[f'rgrad_{al}']=np.where(prim,F.riesz_grad(zz,h,(al,),valid=valid)[al][inner],np.nan).astype(np.float32)   # one order at a time to limit memory
    tag=f'nv30b{km}'; np.savez_compressed(f'rep/{tag}_v3.npz',**out); shutil.copy(f'{SD}/nv30_stack.npz',f'rep/{tag}_stack.npz'); shutil.copy(f'{SD}/nv30_polys.pkl',f'rep/{tag}_polys.pkl')
    added=(valid[inner]&~prim).sum(); r=np.corrcoef(out['rgrad_0.6'][mask],ref['rgrad_0.6'][mask])[0,1]
    print(f'{tag}: real-terrain cells inside the stack grid beyond the primary DEM {added}; total valid {valid.sum()} vs primary {prim.sum()}; r(G0.6, primary) in domain = {r:.4f}',flush=True)
e=(ze[inner]-z0)[prim]; print('district DEM resampled vs stack elevation: max |diff| %.3f m'%np.nanmax(np.abs(e)))
