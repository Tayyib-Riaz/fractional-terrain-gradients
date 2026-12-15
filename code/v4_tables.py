import sys,numpy as np,pandas as pd; sys.path.insert(0,'code'); from v4_lib import *
def ch(A,t,s):
    c=A[(A.type==t)&(A.set==s)].chosen.astype(str).value_counts(); return c.index[0].split('_')[1] if len(c) else ''
L=['| Region | Type | G₀.₆ | Fractional, nested (α) | Smoothed slope, nested (σ, m) | Local relief, nested (m) | TPI, nested (m) | Three conventional (C3) | G₀.₆ added to T9 + C3 |','|---|---|---|---|---|---|---|---|---|']
for tag,nm,res in REG:
    A=load(tag,'v4')
    for t in [x for x in ('RF','Slide','DF','Spread') if x in A.type.unique()]:
        vals=[eff(A,t,s)['m'] for s in ('T9+G*','T9+FRAC','T9+SSLOPE','T9+RELIEF','T9+TPI')]; best=int(np.argmax(vals))
        r=[f3(vals[0])]+[f'{f3(vals[i+1])} ({ch(A,t,s)})' for i,s in enumerate(('T9+FRAC','T9+SSLOPE','T9+RELIEF','T9+TPI'))]; r[best]='**'+r[best]+'**'
        e=eff(A,t,'T9+C3+G*','T9+C3'); lab=NM[t] if not (tag=='wc' and t=='Slide') else 'Slide (incl. falls)'
        L.append(f'| {nm} ({res} m) | {lab} | '+' | '.join(r)+f' | {f3(eff(A,t,"T9+C3")["m"])} | {f3(e["m"])} ({e["se"]:.3f}; {e["pos"]}/{e["n"]}) |')
open('outputs/tables/T4v4.md','w').write('\n'.join(L)); print('\n'.join(L))
