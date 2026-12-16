import glob,sys,numpy as np,pandas as pd; sys.path.insert(0,'code'); from v4_lib import load
from scipy import stats
R=0.28; O=load('nv30','v3'); A=pd.concat([pd.read_csv(f) for f in sorted(glob.glob('rep/v4_nv30_rf_fixed_alpha*.csv'))])
def st(d): d=d.dropna().values; n=len(d); se=d.std(ddof=1)*np.sqrt(1/n+R); return d.mean(),se,2*stats.t.sf(abs(d.mean()/se),n-1),n
au=lambda D,t,s:D[(D.type==t)&(D.set==s)].set_index('run').auc
for tag in ('nv30b8','nv30b4'):
    fs=sorted(glob.glob(f'rep/v4_{tag}_rf_fixed_bnd*.csv'))
    if not fs: continue
    B=pd.concat([pd.read_csv(f) for f in fs]); print(tag,'runs',B.run.nunique(),'| T9 identical to primary: %.1e'%(au(B,'RF','T9')-au(O,'RF','T9')).abs().max())
    for t in ('RF','Slide','DF'):
        g=st(au(B,t,'T9+G*')-au(B,t,'T9')); p=st(au(O,t,'T9+G*')-au(O,t,'T9')); d=st(au(B,t,'T9+G*')-au(O,t,'T9+G*'))
        line=f'  {t:5s} G0.6 gain primary {p[0]:+.4f} | real terrain {g[0]:+.4f} (se {g[1]:.4f}, p {g[2]:.3f}) | difference {d[0]:+.4f} (p {d[2]:.2f})'
        if tag=='nv30b8': line+=' | profile real: '+' '.join(f'{a}:{st(au(B,t,"T9+G*" if a==0.6 else f"T9+r{a}")-au(B,t,"T9"))[0]:+.3f}' for a in (0.4,0.5,0.6,0.7,0.8,0.9))
        print(line)
