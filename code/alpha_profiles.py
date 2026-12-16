import glob,sys,numpy as np,pandas as pd; sys.path.insert(0,'code'); from v4_lib import load
from v4_lib import R
AL=(0.4,0.5,0.6,0.7,0.8,0.9,1.0); rows=[]
for r in ('nv30','waR10','waT10','dk','wc'):
    fs=sorted(glob.glob(f'rep/v4_{r}_rf_fixed_alpha*.csv'))
    if not fs: continue
    A=pd.concat([pd.read_csv(f) for f in fs]); O=load(r,'v3'); runs=sorted(A.run.unique())
    chk=A[A.set.isin(['T9','T9+G*'])].merge(O,on=['run','type','set'],suffixes=('','_o')); 
    for t in [x for x in ('RF','Slide','DF','Spread') if x in A.type.unique()]:
        b=A[(A.type==t)&(A.set=='T9')].set_index('run').auc; row=dict(region=r,type=t,n=len(b),base=b.mean())
        for a in AL:
            x=(A[(A.type==t)&(A.set==('T9+G*' if a==0.6 else f'T9+r{a}'))] if a!=1.0 else O[(O.type==t)&(O.set=='T9+G1')&(O.run.isin(runs))]).set_index('run').auc
            d=(x-b).dropna(); row[a]=d.mean(); row[f'se{a}']=d.std(ddof=1)*np.sqrt(1/len(d)+R) if len(d)>1 else np.nan
        rows.append(row)
    print(r,'runs',len(runs),'check vs included: max diff %.1e'%(chk.auc-chk.auc_o).abs().max())
T=pd.DataFrame(rows); T.to_csv('outputs/benchmarks/alpha_profiles_external.csv',index=False)
print(T[['region','type','n','base']+list(AL)].round(3).to_string(index=False))
