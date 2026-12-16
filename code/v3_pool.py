import sys,numpy as np,pandas as pd; sys.path.insert(0,'code'); from v3_sum import load
from scipy import stats
R=0.28   # largest regional mean of the realised test/train cell ratio after buffering (outputs/realised_ratios.csv)
def eff(D,t,a,b):
    x=D[(D.type==t)&(D.set==a)].set_index('run').auc; y=D[(D.type==t)&(D.set==b)].set_index('run').auc; i=x.index.intersection(y.index); d=(x.loc[i]-y.loc[i]).values; n=len(d)
    return d.mean(), d.std(ddof=1)*np.sqrt(1/n+R)
def re(ms):
    m=np.array([a for a,b in ms]); v=np.array([max(b,1e-5)**2 for a,b in ms]); w=1/v; k=len(m); fe=(w*m).sum()/w.sum(); Q=(w*(m-fe)**2).sum()
    t2=max(0,(Q-(k-1))/(w.sum()-(w*w).sum()/w.sum())); ws=1/(v+t2); mu=(ws*m).sum()/ws.sum(); se=np.sqrt(1/ws.sum())
    q=(ws*(m-mu)**2).sum()/(k-1); seh=se*np.sqrt(max(q,1)); th=stats.t.ppf(0.975,k-1)
    return dict(k=k,mu=mu,se=se,p_DL=2*stats.norm.sf(abs(mu/se)),lo=mu-th*seh,hi=mu+th*seh,p_HKSJ=2*stats.t.sf(abs(mu/seh),k-1),tau=np.sqrt(t2))
EXT=['nv30','waR10','waT10','dk','wc']; ALL=['mz12']+EXT   # wc has no rockfall class; it enters slide and debris-flow pools only
DS={r:load(r) for r in ALL}
rows=[]
for lab,(a,b) in {'G* vs T9':('T9+G*','T9'),'G1 vs T9':('T9+G1','T9'),'G* vs G1':('T9+G*','T9+G1'),'G* vs SSLOPE':('T9+G*','T9+SSLOPE'),'G* vs RELIEF':('T9+G*','T9+RELIEF'),'G* vs TPI':('T9+G*','T9+TPI'),'FRAC vs RELIEF':('T9+FRAC','T9+RELIEF'),'FRAC vs SSLOPE':('T9+FRAC','T9+SSLOPE'),'G* subst. (T7+G* vs T9)':('T7+G*','T9')}.items():
    for t in ('RF','Slide','DF'):
        for setname,regs in (('external',EXT),('all five',ALL)):
            regs=[r for r in regs if t in DS[r].type.unique()]
            if len(regs)<2: continue
            E={r:eff(DS[r],t,a,b) for r in regs}; o=re(list(E.values()))
            loo=[re([E[x] for x in regs if x!=r])['mu'] for r in regs] if len(regs)>2 else []
            rows.append(dict(contrast=lab,type=t,set=setname,regions=','.join(regs),**o,loo_min=min(loo) if loo else np.nan,loo_max=max(loo) if loo else np.nan,per_region='; '.join(f'{r}:{E[r][0]:+.4f}' for r in regs)))
P=pd.DataFrame(rows); P.to_csv('rep/v3_pool.csv',index=False)
pd.set_option('display.width',300); print(P[['contrast','type','set','k','mu','lo','hi','p_HKSJ','tau','loo_min','loo_max','per_region']].to_string(index=False,float_format=lambda v:f'{v:+.4f}'))
