# Paired contrast of tuning benefits (all 14 external region-type combinations):
#   D = (AUC tuned conventional - AUC fixed conventional) - (AUC tuned fractional - AUC fixed fractional), per fold evaluation.
# Positive D: the conventional attribute gains more from tuning than the fractional order does.
import sys,glob,numpy as np,pandas as pd; sys.path.insert(0,'code'); from v4_lib import load,re,R
from scipy import stats
REG=['nv30','waR10','waT10','dk','wc']; NM={'nv30':'Neelum Valley','waR10':'Mount Rainier','waT10':'Thurston bluffs','dk':'Denmark','wc':'Wenchuan'}
F={r:pd.concat([pd.read_csv(f) for f in glob.glob(f'rep/v4_{r}_rf_fixed_fixscale*.csv')]).drop_duplicates(['run','type','set']) for r in REG}; V={r:load(r,'v4') for r in REG}
FAM=[('Smoothed slope','T9+SSLOPE','T9+SS50'),('Local relief','T9+RELIEF','T9+RL50'),('TPI','T9+TPI','T9+TPI50')]
def auc(D,t,s): return D[(D.type==t)&(D.set==s)].set_index('run').auc
def st(d):
    d=d.dropna().values; n=len(d); se=d.std(ddof=1)*np.sqrt(1/n+R); return d.mean(),se,stats.t.ppf(0.975,n-1)*se,n
rows=[]
for r in REG:
    for t in [x for x in ('RF','Slide','DF','Spread') if x in V[r].type.unique()]:
        lf=auc(V[r],t,'T9+FRAC')-auc(F[r],t,'T9+G*'); m,se,ci,n=st(lf); row=dict(region=NM[r],code=r,type=t,n=n,baseline=auc(F[r],t,'T9').mean(),loss_frac=m,loss_frac_se=se)
        for lab,tun,fix in FAM:
            lc=auc(V[r],t,tun)-auc(F[r],t,fix); m,se,ci,_=st(lc); row[f'loss {lab}']=m; row[f'loss {lab} se']=se
            m,se,ci,_=st(lc-lf); row[f'D {lab}']=m; row[f'D {lab} se']=se; row[f'D {lab} ci']=ci
        rows.append(row)
T=pd.DataFrame(rows); T.to_csv('outputs/benchmarks/transfer_contrast_by_region.csv',index=False)
POOL={'RF':['nv30','waR10','waT10','dk'],'Slide':REG,'DF':['nv30','waT10','dk','wc']}; P=[]
for lab,_,_ in FAM:
    for t,regs in POOL.items():
        q=T[(T.type==t)&T.code.isin(regs)]; e=re(list(zip(q[f'D {lab}'],q[f'D {lab} se']))); P.append(dict(family=lab,type=t,**e))
P=pd.DataFrame(P); P.to_csv('outputs/benchmarks/transfer_contrast_pooled.csv',index=False)
print(T[['region','type','loss_frac','loss Smoothed slope','loss Local relief','loss TPI','D Smoothed slope','D Local relief','D TPI']].round(3).to_string(index=False))
print('mean loss, all 14:',T[['loss_frac','loss Smoothed slope','loss Local relief','loss TPI']].mean().round(4).to_dict())
print(P[['family','type','k','mu','lo','hi','p']].round(4).to_string(index=False))
sig=[(r.region,r.type,lab,round(r[f'D {lab}'],3)) for _,r in T.iterrows() for lab,_,_ in FAM if abs(r[f'D {lab}'])>r[f'D {lab} ci']]; print('region-type contrasts whose 95% interval excludes zero:',sig)
