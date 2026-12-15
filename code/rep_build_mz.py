import sys,numpy as np,pickle
sys.path.insert(0,'code'); import rep_lib as L
from scipy.ndimage import map_coordinates
d=__import__('mzdata').load(); names=list(d['names']); S=d['stack']; mask=d['mask']; H,W=mask.shape
z=S[names.index('elevation')].astype(float); z[~mask]=np.nan; polys=pickle.load(open('v3/polys.pkl','rb'))
TM={'RF':'RF','DF':'DF','Slide':'Slide'}
for h,tag in ((12.5,'mz12'),(30.0,'mz30')):
    if h==12.5:
        zz=z; mk=mask; P=[dict(pid=p['pid'],type=p['type'],cells=p['cells'],group=p['group']) for p in polys]; lab=d['lab_any']
        X=d['X']; Y=d['Y']
    else:
        f=h/12.5; Hn=int(H/f); Wn=int(W/f); rr,cc=np.mgrid[:Hn,:Wn]; rows=(rr+0.5)*f-0.5; cols=(cc+0.5)*f-0.5
        zfill=np.where(mask,z,np.nanmean(z)); zz=map_coordinates(zfill,[rows,cols],order=1); mk=map_coordinates(mask.astype(float),[rows,cols],order=1)>0.99; zz[~mk]=np.nan
        P=[]
        for p in polys:
            r_,c_=np.divmod(p['cells'],W); c2=np.unique(np.minimum((r_/f).astype(int),Hn-1)*Wn+np.minimum((c_/f).astype(int),Wn-1)); P.append(dict(pid=p['pid'],type=p['type'],cells=c2,group=p['group']))
        lab=np.zeros(Hn*Wn,bool)
        for p in P: lab[p['cells']]=True
        X=d['X'][0]+np.arange(Wn)*h; Y=d['Y'][0]-np.arange(Hn)*h
    T=L.terrain(zz,h); FR=L.frac_grad(zz,np.isfinite(zz),h,(0.5,0.6,0.7,0.75,0.8,0.85,0.9,1.0,1.25,1.5))
    np.savez_compressed(f'rep/{tag}_stack.npz',mask=mk,lab_any=lab,X=X,Y=Y,h=h,**T,**FR); pickle.dump(P,open(f'rep/{tag}_polys.pkl','wb'))
    sl=S[names.index('slope')][mask] if h==12.5 else None
    if h==12.5: print('check slope corr with original:',np.corrcoef(T['slope'][mask],sl)[0,1].round(3))
    print(tag,zz.shape,'ok',flush=True)
