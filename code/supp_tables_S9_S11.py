# Tables S9 (fixed scales), S10 (kernel shape) and S11 (top-20% capture) -> outputs/tables/TS9.md, TS10.md, TS11.md
# Run after fixed_scale_analysis.py and kernel_analysis.py.
import sys,glob,json,os,numpy as np,pandas as pd; sys.path.insert(0,'code'); from v4_lib import eff,load
from scipy import stats
B='outputs/benchmarks'; os.makedirs('outputs/tables',exist_ok=True)
f3=lambda v:(f'{v:+.3f}').replace('-','−'); NM={'RF':'Rockfall','Slide':'Slide','DF':'Flow','Spread':'Spread'}
RN={'mz12':'Muzaffarabad (dev.)','nv30':'Neelum Valley','waR10':'Mount Rainier','waT10':'Thurston bluffs','dk':'Denmark','wc':'Wenchuan'}
rk={'Neelum':'nv30','Rainier':'waR10','Thurston':'waT10','Denmark':'dk','Wenchuan':'wc'}
tn=lambda r,t: 'Slide (incl. falls)' if (r=='wc' and t=='Slide') else NM[t]
ci=lambda q:f"{f3(q.mu)} ({f3(q.lo)} to {f3(q.hi)})"
def md(name,header,rows):
    L=['| '+' | '.join(header)+' |','|'+'---|'*len(header)]+['| '+' | '.join(r)+' |' for r in rows]; open(f'outputs/tables/{name}.md','w').write('\n'.join(L)); print(name,len(rows),'rows')
# S9
rows=[]; Dv=pd.concat([pd.read_csv(f) for f in sorted(glob.glob('rep/v4_mz12_rf_fixed_devscale*.csv'))]).drop_duplicates(['run','type','set'])
for t in ('RF','Slide','DF'):
    rows.append([RN['mz12'],NM[t],f"{Dv[(Dv.type==t)&(Dv.set=='T9')].auc.mean():.3f}",f3(eff(Dv,t,'T9+G*')['m'])]+[f3(eff(Dv,t,f'T9+{k}50')['m']) for k in ('sslope','relief','tpi')]+['–','–','–'])
T=pd.read_csv(f'{B}/fixed_scale_by_region.csv')
for _,q in T.iterrows():
    r=rk[q.region]; rows.append([RN[r],tn(r,q.type),f'{q.baseline:.3f}',f3(q['G0.6 (fixed)']),f3(q['Smoothed slope 50 m (fixed)']),f3(q['Local relief 50 m (fixed)']),f3(q['TPI 50 m (fixed)']),f3(q['loss SSLOPE']),f3(q['loss RELIEF']),f3(q['loss TPI'])])
P=pd.read_csv(f'{B}/fixed_scale_pooled.csv'); g=lambda c,t:P[(P.contrast==c)&(P.type==t)].iloc[0]
for t in ('RF','Slide','DF'): rows.append(['Pooled external, added to T9',NM[t],'–']+[ci(g(c+' added to T9',t)) for c in ('G0.6 (fixed)','Smoothed slope 50 m (fixed)','Local relief 50 m (fixed)','TPI 50 m (fixed)')]+['–','–','–'])
for t in ('RF','Slide','DF'): rows.append(['Pooled external, G₀.₆ minus attribute',NM[t],'–','–']+[ci(g('G0.6 minus '+c,t)) for c in ('Smoothed slope 50 m (fixed)','Local relief 50 m (fixed)','TPI 50 m (fixed)')]+['–','–','–'])
md('TS9',['Region','Type','Baseline AUC','G₀.₆','Smoothed slope, 50 m','Local relief, 50 m','TPI, 50 m','Loss: smoothed slope','Loss: local relief','Loss: TPI'],rows)
# S10
K=pd.read_csv(f'{B}/kernel_by_region.csv'); km={}
for l in open(f'{B}/kernel_match.jsonl'): d=json.loads(l); km[d['tag']]=d
def sig(r):
    if r=='dk':
        rr=[km[t]['r_match'] for t in ('dkA','dkB','dkC','dkD')]; ss={km[t]['sigma_match'] for t in ('dkA','dkB','dkC','dkD')}
        return f"{'/'.join(str(s) for s in sorted(ss))} ({min(rr):.2f}–{max(rr):.2f})"
    return f"{km[r]['sigma_match']} ({km[r]['r_match']:.2f})"
rows=[[RN[rk[q.region]],tn(rk[q.region],q.type),sig(rk[q.region])]+[f3(q[c]) for c in ('G0.6','Matched Gaussian','Tempered 4 km','Tempered 1 km','Tempered 250 m')] for _,q in K.iterrows()]
P=pd.read_csv(f'{B}/kernel_pooled.csv'); C=('Matched Gaussian','Tempered 4 km','Tempered 1 km','Tempered 250 m')
for t in ('RF','Slide','DF'): rows.append(['Pooled external, added to T9',NM[t],'–']+[ci(g(c+' added to T9',t)) for c in ('G0.6',)+C])
for t in ('RF','Slide','DF'): rows.append(['Pooled external, G₀.₆ minus attribute',NM[t],'–','–']+[ci(g('G0.6 minus '+c,t)) for c in C])
md('TS10',['Region','Type','Matched σ, m (r with G₀.₆)','G₀.₆','Matched Gaussian','Tempered, ℓ = 4 km','Tempered, ℓ = 1 km','Tempered, ℓ = 250 m'],rows)
# S11 top-20% capture
R=0.2546; rows=[]
def effc(D,t,a,b='T9'):
    x=D[(D.type==t)&(D.set==a)].set_index('run').cap20; y=D[(D.type==t)&(D.set==b)].set_index('run').cap20; i=x.index.intersection(y.index); d=(x.loc[i]-y.loc[i]).values; n=len(d)
    se=d.std(ddof=1)*np.sqrt(1/n+R); p=2*stats.t.sf(abs(d.mean()/se),n-1) if se>0 else 1.0; return d.mean(),se,p
for r in RN:
    A=load(r,'v3')
    for t in [x for x in ('RF','Slide','DF','Spread') if x in A.type.unique()]:
        m,se,p=effc(A,t,'T9+G*'); m1,_,_=effc(A,t,'T9+G1')
        rows.append([RN[r],tn(r,t),f"{A[(A.type==t)&(A.set=='T9')].cap20.mean():.3f}",f'{f3(m)} ({se:.3f})',f'{p:.2f}' if p>=0.01 else ('<0.001' if p<0.001 else f'{p:.3f}'),f3(m1)])
md('TS11',['Region','Type','Baseline top-20% capture','+ G₀.₆ (corrected SE)','p','+ G₁ (α = 1)'],rows)
