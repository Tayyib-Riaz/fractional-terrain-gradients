# Does G0.6 separate coherently oriented steep terrain from isolated steep cells at the same local slope?
# Coherence C = |Gaussian mean of the gradient vector| / Gaussian mean of the gradient magnitude (sigma = 100 m), in [0, 1].
import sys,pickle,numpy as np,pandas as pd; from scipy.ndimage import gaussian_filter, distance_transform_edt
from scipy import stats
OUT=sys.argv[1] if len(sys.argv)>1 else 'outputs/benchmarks'
REG=[('mz12','Muzaffarabad'),('nv30','Neelum Valley'),('waR10','Mount Rainier')]; rows=[]; curves=[]; rng=np.random.default_rng(0)
for tag,name in REG:
    d=np.load(f'rep/{tag}_stack.npz'); z=d['elevation'].astype(float); h=float(d['h']); m=d['mask']; valid=np.isfinite(z)
    idx=distance_transform_edt(~valid,return_distances=False,return_indices=True); zf=z[tuple(idx)]; gy,gx=np.gradient(zf,h); mag=np.hypot(gx,gy); s=100/h
    C=np.hypot(gaussian_filter(gx,s),gaussian_filter(gy,s))/np.maximum(gaussian_filter(mag,s),1e-9); slope=np.degrees(np.arctan(mag)); G=np.load(f'rep/{tag}_v3.npz')['rgrad_0.6']
    lab=d['lab_any'].reshape(m.shape); polys=pickle.load(open(f'rep/{tag}_polys.pkl','rb')); typ=np.zeros(m.size,np.int8)
    for p in polys: typ[p['cells']]={'RF':1,'Slide':2,'DF':3}.get(p['type'],0)
    typ=typ.reshape(m.shape); bins=np.arange(10,55,5); rho=[]; ratio=[]; zs={1:[],2:[],3:[]}; zc={1:[],2:[],3:[]}; w=[]
    for lo in bins[:-1]:
        b=m&(slope>=lo)&(slope<lo+5)
        if b.sum()<3000: continue
        g=G[b]; c=C[b]; i=rng.choice(b.sum(),min(200000,b.sum()),replace=False); rho.append(stats.spearmanr(g[i],c[i])[0]); t1,t2=np.quantile(c,[1/3,2/3]); ratio.append(np.median(g[c>=t2])/np.median(g[c<=t1])); w.append(b.sum())
        for k,lab3 in ((0,'low'),(1,'middle'),(2,'high')):
            sel=(c<=t1) if k==0 else ((c>=t2) if k==2 else ((c>t1)&(c<t2))); curves.append(dict(region=name,slope=lo+2.5,coherence=lab3,G=np.median(g[sel])))
        bg=b&~lab; mu,sd=G[bg].mean(),G[bg].std(); muc,sdc=C[bg].mean(),C[bg].std()
        for k in (1,2,3):
            q=b&(typ==k)
            if q.sum()>=50: zs[k].append(((G[q].mean()-mu)/sd,q.sum())); zc[k].append(((C[q].mean()-muc)/sdc,q.sum()))
    wm=lambda L:(np.average([a for a,_ in L],weights=[n for _,n in L]) if L else np.nan)
    rows.append(dict(region=name,rho=np.average(rho,weights=w),rho_min=min(rho),rho_max=max(rho),ratio=np.average(ratio,weights=w),**{f'dG_{n}':wm(zs[k]) for k,n in ((1,'RF'),(2,'Slide'),(3,'DF'))},**{f'dC_{n}':wm(zc[k]) for k,n in ((1,'RF'),(2,'Slide'),(3,'DF'))}))
    print(name,'done',flush=True)
T=pd.DataFrame(rows); T.to_csv(f'{OUT}/coherence_summary.csv',index=False); pd.DataFrame(curves).to_csv(f'{OUT}/coherence_curves.csv',index=False); print(T.round(3).to_string(index=False))
