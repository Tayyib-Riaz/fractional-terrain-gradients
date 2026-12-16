# Builds the features and tags of three robustness analyses (run after the build and features stages):
#   Mount Rainier boundary treatments (Table S3), Thurston without earthflows (Table S5), Wenchuan with the whole DEM as domain (Table S7).
import sys,os,shutil,pickle,numpy as np; sys.path.insert(0,'code'); import fops as F, rep_lib as L
from PIL import Image; Image.MAX_IMAGE_PIXELS=None
d=np.load('rep/waR10_stack.npz'); z=d['elevation'].astype(float); h=float(d['h']); valid=np.isfinite(z); out=dict(np.load('rep/waR10_v3.npz'))
for P in (256,512): out[f'rgrad_0.6_P{P}']=F.riesz_grad(z,h,(0.6,),valid=valid,P=P)[0.6].astype(np.float32)
zm=np.where(valid,z,np.nanmean(z)); out['rgrad_0.6_meanfill']=np.where(valid,F.riesz_grad(zm,h,(0.6,),valid=None,P=128)[0.6],np.nan).astype(np.float32)
im=Image.open('uploads/8c00055e-WA_Rainier_3DEP10.tif'); s=im.tag_v2[33550][0]; lon_ul,lat_ul=im.tag_v2[33922][3:5]; dem=np.array(im).astype(float); dem[dem<0]=0.0
zf,*_=L.resample_lonlat(dem,lon_ul,lat_ul,s,s,10.0)
out['rgrad_0.6_fulltile']=np.where(valid,F.riesz_grad(zf,h,(0.6,),valid=np.isfinite(zf),P=128)[0.6],np.nan).astype(np.float32); np.savez_compressed('rep/waR10_v3.npz',**out)
P=pickle.load(open('rep/waT10_polys.pkl','rb')); pickle.dump([p for p in P if not (p['type']=='DF' and p['mov']=='Deep-seated earthflow')],open('rep/waT10d_polys.pkl','wb'))
shutil.copy('rep/waT10_stack.npz','rep/waT10d_stack.npz'); shutil.copy('rep/waT10_v3.npz','rep/waT10d_v3.npz')
d=np.load('rep/wc_stack.npz'); S={k:d[k] for k in d.files}; S['mask']=np.isfinite(d['elevation']); np.savez_compressed('rep/wcf_stack.npz',**S)
shutil.copy('rep/wc_polys.pkl','rep/wcf_polys.pkl'); shutil.copy('rep/wc_v3.npz','rep/wcf_v3.npz'); print('extra tags ok')
