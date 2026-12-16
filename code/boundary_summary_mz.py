import glob,pandas as pd,numpy as np,sys
R=0.28; AL=(0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0,1.25,1.5)
O=pd.read_csv('rep/cv_mz12_dev.csv')
def prof(D,t):
    out={}
    b=D[(D.type==t)&(D.set=='T9')].set_index('run').auc
    for a in AL:
        x=D[(D.type==t)&(D.set==f'T9+r{a}')].set_index('run').auc; d=(x-b).dropna(); out[a]=(d.mean(),d.std(ddof=1)*np.sqrt(1/len(d)+R) if len(d)>1 else np.nan,len(d))
    return out
def sel(p):
    lt=[a for a in AL if a<1]; best=max(p[a][0] for a in lt); return max(a for a in lt if p[a][0]>=best-0.001)
tags=[('primary',O)]+[(t,pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'rep/cv_{t}_alpha_sets*.csv'))])) for t in ('mz12b0','mz12b1000','mz12b2000','mz12b4000','mz12b6000') if glob.glob(f'rep/cv_{t}_alpha_sets*.csv')]
for t in ('RF','Slide','DF'):
    print('==',t)
    for name,D in tags:
        runs=sorted(D.run.unique()); Dp=O[O.run.isin(runs)] if name!='primary' else O
        p=prof(D,t); print(f'{name:10s} n={p[0.6][2]:2d} '+' '.join(f'{a}:{p[a][0]:+.3f}' for a in AL)+f' | selected {sel(p)} | G0.6 {p[0.6][0]:+.4f}±{p[0.6][1]:.4f}')
