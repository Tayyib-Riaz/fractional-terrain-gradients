import sys,numpy as np,pandas as pd,os; sys.path.insert(0,'code'); from v3_sum import load
from scipy import stats
R=0.2546; f=lambda v:(f'{v:+.3f}').replace('-','−')
NM={'RF':'Rockfall','Slide':'Slide','DF':'Debris flow','Spread':'Spread'}
def eff(D,t,a,b='T9'):
    x=D[(D.type==t)&(D.set==a)].set_index('run').auc; y=D[(D.type==t)&(D.set==b)].set_index('run').auc; i=x.index.intersection(y.index); d=(x.loc[i]-y.loc[i]).values; n=len(d)
    se=d.std(ddof=1)*np.sqrt(1/n+R); return d.mean(),se,(2*stats.t.sf(abs(d.mean()/se),n-1) if se>0 else 1)
ROWS=[('Rainier','3DEP 10 m (primary)','waR10',False),('Rainier','3DEP aggregated to 30 m','waR10a30',True),('Rainier','GLO-30, 30 m','waR30',True),('Rainier','3DEP 10 m, full tile','waR10f',True),
      ('Thurston','3DEP 10 m (primary)','waT10',False),('Thurston','3DEP aggregated to 30 m','waT10a30',True),('Thurston','GLO-30, 30 m','waT30',True),('Thurston','3DEP 10 m, full tile','waT10f',True),
      ('Neelum','30 m (primary)','nv30',False),('Neelum','30 m, full DEM extent','nv30f',True),
      ('Denmark','30 m (primary)','dk',False),('Denmark','30 m, land of the four tiles','dkf',True),
      ('Muzaffarabad','12.5 m (development)','mz12',False),('Muzaffarabad','resampled to 30 m','mz30',True)]
L=['| Region | Grid and domain | Type | Baseline AUC | + G₀.₆ | p | + G₁ | G₀.₆ replaces slope, curvature |','|---|---|---|---|---|---|---|---|']
for reg,lab,tag,fx in ROWS:
    D=load(tag,'rf',fx)
    if D is None: L.append(f'| {reg} | {lab} | – | (pending) | | | | |'); continue
    for t in [x for x in ('RF','Slide','DF','Spread') if x in D.type.unique()]:
        m,se,p=eff(D,t,'T9+G*'); L.append(f'| {reg} | {lab} | {NM[t]} | {D[(D.type==t)&(D.set=="T9")].auc.mean():.3f} | {f(m)} ({se:.3f}) | {p:.2f} | {f(eff(D,t,"T9+G1")[0])} | {f(eff(D,t,"T7+G*")[0])} |')
open('outputs/tables/T6.md','w').write('\n'.join(L)); print('\n'.join(L))
