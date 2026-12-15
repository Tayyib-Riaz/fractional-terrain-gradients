# Fixed-scale benchmark: conventional attributes at the development-selected scale (50 m) vs fixed G0.6, external regions
import sys,glob,numpy as np,pandas as pd; sys.path.insert(0,'code'); from v4_lib import eff,re,load
from scipy import stats
OUT='outputs/benchmarks'; REG=['nv30','waR10','waT10','dk','wc']; NM={'nv30':'Neelum','waR10':'Rainier','waT10':'Thurston','dk':'Denmark','wc':'Wenchuan'}
F={r:pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'rep/v4_{r}_rf_fixed_fixscale*.csv'))]).drop_duplicates(['run','type','set']) for r in REG}
# reproduction check against included files
for r in REG:
    O=load(r,'v3'); m=F[r][F[r].set.isin(['T9','T9+G*'])].merge(O,on=['run','type','set'],suffixes=('','_o'))
    print(f'{r}: runs {F[r].run.nunique()}, rows matched {len(m)}, max |AUC diff| vs included = {(m.auc-m.auc_o).abs().max():.1e}')
SETS={'T9+G*':'G0.6 (fixed)','T9+SS50':'Smoothed slope 50 m (fixed)','T9+RL50':'Local relief 50 m (fixed)','T9+TPI50':'TPI 50 m (fixed)'}
rows=[]
for r in REG:
    A=F[r]; V=load(r,'v4')
    for t in [x for x in ('RF','Slide','DF','Spread') if x in A.type.unique()]:
        row=dict(region=NM[r],type=t,baseline=A[(A.type==t)&(A.set=='T9')].auc.mean())
        for s,lab in SETS.items(): e=eff(A,t,s); row[lab]=e['m']; row[lab+' se']=e['se']
        for s in ('T9+SSLOPE','T9+RELIEF','T9+TPI'): row[s.replace('T9+','tuned ')]=eff(V,t,s)['m']
        for s in ('T9+SS50','T9+RL50','T9+TPI50'): e=eff(A,t,'T9+G*',s); row['G0.6 minus '+s[3:]]=e['m']; row['G0.6 minus '+s[3:]+' se']=e['se']; row['G0.6 minus '+s[3:]+' p']=e['p']
        rows.append(row)
T=pd.DataFrame(rows); T.to_csv(f'{OUT}/fixed_scale_by_region.csv',index=False)
show=['region','type','baseline']+list(SETS.values())+['tuned SSLOPE','tuned RELIEF','tuned TPI']
print(T[show].round(3).to_string(index=False))
# pooled (DL + HKSJ), same region sets as manuscript
POOL={'RF':['nv30','waR10','waT10','dk'],'Slide':REG,'DF':['nv30','waT10','dk','wc']}
P=[]
for t,regs in POOL.items():
    for s,lab in list(SETS.items()):
        ms=[(eff(F[r],t,s)['m'],eff(F[r],t,s)['se']) for r in regs]; q=re(ms); P.append(dict(contrast=lab+' added to T9',type=t,**q))
    for s in ('T9+SS50','T9+RL50','T9+TPI50'):
        ms=[(eff(F[r],t,'T9+G*',s)['m'],eff(F[r],t,'T9+G*',s)['se']) for r in regs]; q=re(ms)
        loo=[re([x for j,x in enumerate(ms) if j!=i])['mu'] for i in range(len(ms))]
        P.append(dict(contrast='G0.6 minus '+SETS[s],type=t,**q,loo_min=min(loo),loo_max=max(loo)))
P=pd.DataFrame(P); P.to_csv(f'{OUT}/fixed_scale_pooled.csv',index=False); print(P.round(4).to_string(index=False))
# top-20% capture, same contrasts (descriptive)
C=[]
for r in REG:
    A=F[r]
    for t in A.type.unique():
        b=A[(A.type==t)&(A.set=='T9')].groupby('run').cap20.mean()
        C.append(dict(region=NM[r],type=t,**{lab:(A[(A.type==t)&(A.set==s)].groupby('run').cap20.mean()-b).mean() for s,lab in SETS.items()}))
pd.DataFrame(C).to_csv(f'{OUT}/fixed_scale_cap20.csv',index=False); print(pd.DataFrame(C).round(3).to_string(index=False))
# loss from fixing the setting: gain of the family tuned inside the training folds minus its gain at the fixed setting
rk={v:k for k,v in NM.items()}
T['tuned FRAC']=[eff(load(rk[r],'v4'),t,'T9+FRAC')['m'] for r,t in zip(T.region,T.type)]
T['loss FRAC']=T['tuned FRAC']-T['G0.6 (fixed)']
for a,b in (('SSLOPE','Smoothed slope 50 m (fixed)'),('RELIEF','Local relief 50 m (fixed)'),('TPI','TPI 50 m (fixed)')): T['loss '+a]=T['tuned '+a]-T[b]
T.to_csv(f'{OUT}/fixed_scale_by_region.csv',index=False)
H=T[T.baseline<0.9]; print('mean loss from fixing (terrain-only AUC < 0.90, n=%d):'%len(H)); print(H[['loss FRAC','loss SSLOPE','loss RELIEF','loss TPI']].mean().round(4).to_string())
