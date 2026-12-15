import sys,numpy as np,pandas as pd; sys.path.insert(0,'code'); from v4_lib import *
V3={r:load(r,'v3') for r,_,_ in REG}; V4={r:load(r,'v4') for r,_,_ in REG}
C=[('G₀.₆ added to T9',V3,'T9+G*','T9'),('G₀.₆ replaces slope and curvature',V3,'T7+G*','T9'),('G₁ (α = 1) added to T9',V3,'T9+G1','T9'),
   ('G₀.₆ minus smoothed slope',V4,'T9+G*','T9+SSLOPE'),('G₀.₆ minus local relief',V4,'T9+G*','T9+RELIEF'),('G₀.₆ minus TPI',V4,'T9+G*','T9+TPI'),
   ('Nested fractional minus nested relief',V4,'T9+FRAC','T9+RELIEF'),('G₀.₆ added to T9 + C3',V4,'T9+C3+G*','T9+C3'),('C3 added to T9',V4,'T9+C3','T9')]
rows=[]
for lab,DS,a,b in C:
    for t in ('RF','Slide','DF'):
        for sname,regs in (('external',EXT),('external + development',['mz12']+EXT),('external excl. Wenchuan',[x for x in EXT if x!='wc'])):
            if sname=='external + development' and lab!='G₀.₆ added to T9': continue
            if sname=='external excl. Wenchuan' and (t=='RF' or lab not in ('G₀.₆ added to T9','G₀.₆ added to T9 + C3')): continue
            regs=[r for r in regs if t in DS[r].type.unique()]; E={r:eff(DS[r],t,a,b) for r in regs}
            o=re([(E[r]['m'],E[r]['se']) for r in regs]); loo=[re([(E[x]['m'],E[x]['se']) for x in regs if x!=r])['mu'] for r in regs] if len(regs)>2 else [np.nan]
            rows.append(dict(contrast=lab,type=t,set=sname,regions=', '.join({'nv30':'NV','waR10':'MR','waT10':'TB','dk':'DK','wc':'WC','mz12':'MZ'}[r] for r in regs),loo_min=min(loo),loo_max=max(loo),**o,**{f'd_{r}':E[r]['m'] for r in regs},**{f'ci_{r}':E[r]['ci'] for r in regs}))
P=pd.DataFrame(rows); P.to_csv('rep/v4_pool.csv',index=False)
L=['| Contrast | Type | Regions | Pooled ΔAUC | 95% CI (HKSJ) | p | τ | Leave-one-out range |','|---|---|---|---|---|---|---|---|']
for _,q in P.iterrows():
    lo='–' if np.isnan(q.loo_min) else f'{f3(q.loo_min)} to {f3(q.loo_max)}'
    L.append(f'| {q.contrast} | {NM[q.type]} | {q.regions}{" (+ development)" if q.set=="external + development" else (" (Wenchuan excluded)" if q.set=="external excl. Wenchuan" else "")} | {f3(q.mu)} | {f3(q.lo)} to {f3(q.hi)} | {q.p:.2f} | {q.tau:.3f} | {lo} |')
open('outputs/tables/T5v4.md','w').write('\n'.join(L)); print(P[['contrast','type','set','regions','mu','lo','hi','p']].round(4).to_string())
