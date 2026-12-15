import sys,numpy as np,pandas as pd,pickle,collections,os; sys.path.insert(0,'code'); from v3_sum import load
from scipy import stats
R=0.2546; f=lambda v:(f'{v:+.3f}').replace('-','−')
NM={'RF':'Rockfall','Slide':'Slide','DF':'Debris flow','Spread':'Spread'}
def eff(D,t,a,b='T9'):
    x=D[(D.type==t)&(D.set==a)].set_index('run').auc; y=D[(D.type==t)&(D.set==b)].set_index('run').auc; i=x.index.intersection(y.index); d=(x.loc[i]-y.loc[i]).values; n=len(d)
    se=d.std(ddof=1)*np.sqrt(1/n+R); return d.mean(),se,(2*stats.t.sf(abs(d.mean()/se),n-1) if se>0 else 1),(d>0).sum(),n
out='outputs/figures/v3tab'; os.makedirs(out,exist_ok=True)
REG=[('mz12','Muzaffarabad','12.5'),('nv30','Neelum Valley','30'),('waR10','Mount Rainier','10'),('waT10','Thurston bluffs','10'),('dk','Denmark','30'),('wc','Wenchuan','30')]
TAGS={'dk':['dkA','dkB','dkC','dkD']}
# T1 data
SET={'Muzaffarabad':'Lesser Himalaya, seismic','Neelum Valley':'Higher Himalaya, seismic','Mount Rainier':'Glaciated stratovolcano','Thurston bluffs':'Glacial-sediment coastal bluffs','Wenchuan':'Longmen Shan, co-seismic','Denmark':'Glacial lowland and coast'}
DEM={'Muzaffarabad':'ALOS PALSAR RTC','Neelum Valley':'ALOS PALSAR RTC','Mount Rainier':'USGS 3DEP; GLO-30','Thurston bluffs':'USGS 3DEP; GLO-30','Wenchuan':'Inventory DEM','Denmark':'Copernicus GLO-30'}
SRC={'Muzaffarabad':'[@riazRS]','Neelum Valley':'[@neelumInv]','Mount Rainier':'[@wgs_ls]','Thurston bluffs':'[@wgs_ls]','Wenchuan':'[@fan2019essd]','Denmark':'[@luetzenburg2022]'}
DOM={'Muzaffarabad':'study area','Neelum Valley':'≤ 750 m','Mount Rainier':'≤ 750 m','Thurston bluffs':'≤ 750 m','Wenchuan':'≤ 750 m','Denmark':'≤ 750 m'}
L=['| Region | Setting | DEM (cell, m) | Inventory | Falls | Slides | Debris flows | Spreads | Domain | Area (km²) | Cover (%) |','|---|---|---|---|---|---|---|---|---|---|---|']
for tag,nm,res in REG:
    c=collections.Counter(); km=0; cov=0
    for t in TAGS.get(tag,[tag]):
        d=np.load(f'rep/{t}_stack.npz'); m=d['mask']; h=float(d['h']); M=m.ravel(); km+=m.sum()*h*h/1e6; cov+=d['lab_any'][M].sum()*h*h/1e6
        for p in pickle.load(open(f'rep/{t}_polys.pkl','rb')):
            if M[p['cells']].any(): c[p['type']]+=1
    rs={'waR10':'10; 30','waT10':'10; 30','mz12':'12.5; 30'}.get(tag,res)
    L.append(f'| {nm} | {SET[nm]} | {DEM[nm]} ({rs}) | {SRC[nm]} | {c.get("RF","–")} | {c.get("Slide","–")} | {c.get("DF","–")} | {c.get("Spread","–")} | {DOM[nm]} | {km:.0f} | {100*cov/km:.1f} |')
open(f'{out}/T1.md','w').write('\n'.join(L))
# T2 development (Muzaffarabad): terrain-only + 16 factor at selected orders
D=pd.read_csv('rep/cv_mz12_dev.csv'); E=pd.read_csv('v3/frac/frac_cv_v3dev.csv')
L=['| Model | Type | Baseline AUC | α = 0.4 | α = 0.5 | α = 0.6 | α = 0.7 | α = 0.8 | α = 1.0 | α = 1.25 | Substitution at α = 0.6 |','|---|---|---|---|---|---|---|---|---|---|---|']
for lab,X,b,pre,sub in (('9 terrain factors',D,'T9','T9+r','T7+r0.6'),('16 factors',E,'P16','P16+rgrad_','P14+rgrad_0.6')):
    for t in ('RF','Slide','DF'):
        bb=X[(X.type==t)&(X.set==b)].auc.mean(); cells=[f(eff(X,t,f'{pre}{a}',b)[0]) for a in (0.4,0.5,0.6,0.7,0.8,1.0,1.25)]
        cells[2]='**'+cells[2]+'**'; L.append(f'| {lab} | {NM[t]} | {bb:.3f} | '+' | '.join(cells)+f' | {f(eff(X,t,sub,b)[0])} |')
open(f'{out}/T2.md','w').write('\n'.join(L))
# T3 frozen test per region, RF and GBM
L=['| Region | Type | Test n | Baseline AUC | RF: + G₀.₆ | runs > 0 | p | RF: G₀.₆ replaces slope, curvature | RF: + G₁ (α = 1) | GBM: + G₀.₆ | GBM: + G₁ |','|---|---|---|---|---|---|---|---|---|---|---|']
for tag,nm,res in REG:
    A=load(tag); B=load(tag,'gbm')
    for t in [x for x in ('RF','Slide','DF','Spread') if x in A.type.unique()]:
        m,se,p,npos,n=eff(A,t,'T9+G*'); nt=A[(A.type==t)&(A.set=='T9')].n_test.mean()
        L.append(f'| {nm} ({res} m) | {NM[t] if not (tag=="wc" and t=="Slide") else "Slide (incl. falls)"} | {nt:.0f} | {A[(A.type==t)&(A.set=="T9")].auc.mean():.3f} | {f(m)} ({se:.3f}) | {npos}/{n} | {p:.2f} | {f(eff(A,t,"T7+G*")[0])} | {f(eff(A,t,"T9+G1")[0])} | {f(eff(B,t,"T9+G*")[0])} | {f(eff(B,t,"T9+G1")[0])} |')
open(f'{out}/T3.md','w').write('\n'.join(L))
# T4 benchmark per region with chosen scales
def ch(A,t,s):
    c=A[(A.type==t)&(A.set==s)].chosen.astype(str).value_counts(); return c.index[0].split('_')[1] if len(c) else ''
L=['| Region | Type | G₀.₆ | Fractional, nested (modal α) | Smoothed slope, nested (modal σ, m) | Local relief, nested (modal scale, m) | TPI, nested (modal scale, m) |','|---|---|---|---|---|---|---|']
for tag,nm,res in REG:
    A=load(tag)
    for t in [x for x in ('RF','Slide','DF','Spread') if x in A.type.unique()]:
        r=[f(eff(A,t,'T9+G*')[0])]+[f'{f(eff(A,t,s)[0])} ({ch(A,t,s)})' for s in ('T9+FRAC','T9+SSLOPE','T9+RELIEF','T9+TPI')]
        best=np.argmax([eff(A,t,s)[0] for s in ('T9+G*','T9+FRAC','T9+SSLOPE','T9+RELIEF','T9+TPI')]); r[best]='**'+r[best]+'**'
        L.append(f'| {nm} ({res} m) | {NM[t]} | '+' | '.join(r)+' |')
open(f'{out}/T4.md','w').write('\n'.join(L))
# T5 pooled
P=pd.read_csv('rep/v3_pool.csv'); L=['| Contrast | Type | Regions | Pooled ΔAUC | 95% CI (HKSJ) | p | τ | Leave-one-out range |','|---|---|---|---|---|---|---|---|']
LAB={'G* vs T9':'G₀.₆ added to T9','G* subst. (T7+G* vs T9)':'G₀.₆ replaces slope and curvature','G1 vs T9':'G₁ (α = 1) added to T9','G* vs G1':'G₀.₆ minus G₁','G* vs SSLOPE':'G₀.₆ minus smoothed slope','G* vs RELIEF':'G₀.₆ minus local relief','G* vs TPI':'G₀.₆ minus TPI','FRAC vs SSLOPE':'Nested fractional minus nested smoothed slope','FRAC vs RELIEF':'Nested fractional minus nested relief'}
for c in LAB:
    for t in ('RF','Slide','DF'):
        for s in (('external','all five') if c=='G* vs T9' else ('external',)):
            q=P[(P.contrast==c)&(P.type==t)&(P.set==s)]
            if len(q)==0: continue
            q=q.iloc[0]; lo='–' if np.isnan(q.loo_min) else f'{f(q.loo_min)} to {f(q.loo_max)}'
            L.append(f'| {LAB[c]} | {NM[t]} | {"external" if s=="external" else "external + development"} ({int(q.k)}) | {f(q.mu)} | {f(q.lo)} to {f(q.hi)} | {q.p_HKSJ:.2f} | {q.tau:.3f} | {lo} |')
open(f'{out}/T5.md','w').write('\n'.join(L)); print('tables ok')
