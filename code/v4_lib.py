import glob,numpy as np,pandas as pd
from scipy import stats
R=0.28   # largest regional mean of the realised test/train cell ratio after buffering (outputs/realised_ratios.csv)
def load(name,ver='v4',model='rf',fixed=False):
    pat=f'rep/{ver}_{name}_{model}{"_fixed" if fixed else ""}*.csv'; fs=[f for f in sorted(glob.glob(pat)) if (('_fixed' in f)==fixed) and '_pad' not in f and '_smoke' not in f]
    return pd.concat([pd.read_csv(f) for f in fs]) if fs else None
def eff(D,t,a,b='T9'):
    x=D[(D.type==t)&(D.set==a)].set_index('run').auc; y=D[(D.type==t)&(D.set==b)].set_index('run').auc; i=x.index.intersection(y.index); d=(x.loc[i]-y.loc[i]).values; n=len(d)
    se=d.std(ddof=1)*np.sqrt(1/n+R); return dict(m=d.mean(),se=se,ci=stats.t.ppf(0.975,n-1)*se,p=(2*stats.t.sf(abs(d.mean()/se),n-1) if se>0 else 1.0),pos=int((d>0).sum()),n=n)
def re(ms):
    m=np.array([a for a,b in ms]); v=np.array([max(b,1e-5)**2 for a,b in ms]); w=1/v; k=len(m); fe=(w*m).sum()/w.sum(); Q=(w*(m-fe)**2).sum()
    t2=max(0,(Q-(k-1))/(w.sum()-(w*w).sum()/w.sum())); ws=1/(v+t2); mu=(ws*m).sum()/ws.sum(); se=np.sqrt(1/ws.sum())
    q=(ws*(m-mu)**2).sum()/(k-1); seh=se*np.sqrt(max(q,1)); th=stats.t.ppf(0.975,k-1)
    return dict(k=k,mu=mu,lo=mu-th*seh,hi=mu+th*seh,p=2*stats.t.sf(abs(mu/seh),k-1),tau=np.sqrt(t2))
REG=[('mz12','Muzaffarabad','12.5'),('nv30','Neelum Valley','30'),('waR10','Mount Rainier','10'),('waT10','Thurston bluffs','10'),('dk','Denmark','30'),('wc','Wenchuan','30')]
EXT=['nv30','waR10','waT10','dk','wc']
NM={'RF':'Rockfall','Slide':'Slide','DF':'Debris flow','Spread':'Spread'}
f3=lambda v:(f'{v:+.3f}').replace('-','−')
