# Kernel-shape comparison: G0.6 (power law) vs matched Gaussian-smoothed slope and tempered G0.6 (tail cut at ell)
import sys,glob,json,numpy as np,pandas as pd; sys.path.insert(0,'code'); from v4_lib import eff,re,load
OUT='outputs/benchmarks'; REG=['nv30','waR10','waT10','dk','wc']; NM={'nv30':'Neelum','waR10':'Rainier','waT10':'Thurston','dk':'Denmark','wc':'Wenchuan'}
F={r:pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'rep/v4_{r}_rf_fixed_kernel*.csv'))]).drop_duplicates(['run','type','set']) for r in REG}
for r in REG:
    O=load(r,'v3'); m=F[r][F[r].set.isin(['T9','T9+G*'])].merge(O,on=['run','type','set'],suffixes=('','_o'))
    print(f'{r}: runs {F[r].run.nunique()}, max |AUC diff| vs included = {(m.auc-m.auc_o).abs().max():.1e}')
SETS={'T9+G*':'G0.6','T9+Gmatch':'Matched Gaussian','T9+T4000':'Tempered 4 km','T9+T1000':'Tempered 1 km','T9+T250':'Tempered 250 m'}
rows=[]
for r in REG:
    A=F[r]
    for t in [x for x in ('RF','Slide','DF','Spread') if x in A.type.unique()]:
        row=dict(region=NM[r],type=t,baseline=A[(A.type==t)&(A.set=='T9')].auc.mean())
        for s,l in SETS.items(): row[l]=eff(A,t,s)['m']
        for s in ('T9+Gmatch','T9+T250'): e=eff(A,t,'T9+G*',s); row['G0.6 minus '+SETS[s]]=e['m']; row['p '+SETS[s]]=e['p']
        rows.append(row)
T=pd.DataFrame(rows); T.to_csv(f'{OUT}/kernel_by_region.csv',index=False); print(T.round(3).to_string(index=False))
POOL={'RF':['nv30','waR10','waT10','dk'],'Slide':REG,'DF':['nv30','waT10','dk','wc']}; P=[]
for t,regs in POOL.items():
    for s,l in SETS.items(): q=re([(eff(F[r],t,s)['m'],eff(F[r],t,s)['se']) for r in regs]); P.append(dict(contrast=l+' added to T9',type=t,**q))
    for s in ('T9+Gmatch','T9+T4000','T9+T1000','T9+T250'):
        ms=[(eff(F[r],t,'T9+G*',s)['m'],eff(F[r],t,'T9+G*',s)['se']) for r in regs]; q=re(ms); P.append(dict(contrast='G0.6 minus '+SETS[s],type=t,**q))
P=pd.DataFrame(P); P.to_csv(f'{OUT}/kernel_pooled.csv',index=False); print(P[['contrast','type','k','mu','lo','hi','p','tau']].round(4).to_string(index=False))
