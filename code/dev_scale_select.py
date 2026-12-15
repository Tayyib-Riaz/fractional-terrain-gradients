# Development-region (Muzaffarabad) profile of conventional attributes over six scales; fixed-scale selection
# Rule (mirrors protocol/00 for alpha): scale maximising mean rockfall dAUC vs T9; ties within 0.001 -> smaller scale.
import sys,glob,pandas as pd,numpy as np; sys.path.insert(0,'code'); from v4_lib import eff
D=pd.concat([pd.read_csv(f) for f in sorted(glob.glob('rep/v4_mz12_rf_fixed_devscale*.csv'))])
O=pd.concat([pd.read_csv(f) for f in sorted(glob.glob('rep/v3_mz12_rf_r*.csv'))])
k=['run','type','set']; m=D[D.set.isin(['T9','T9+G*'])].merge(O,on=k,suffixes=('','_o'))
print('reproduction of T9 / T9+G* vs included v3 files: max |dAUC| =',(m.auc-m.auc_o).abs().max())
SC=(25,50,100,250,500,1000); rows=[]
for fam in ('sslope','relief','tpi'):
    for t in ('RF','Slide','DF'):
        for s in SC: e=eff(D,t,f'T9+{fam}{s}'); rows.append(dict(family=fam,type=t,scale=s,dauc=e['m'],se=e['se'],pos=e['pos']))
P=pd.DataFrame(rows); P.to_csv('outputs/benchmarks/dev_scale_profile.csv',index=False)
print(P.pivot_table(index=['family','type'],columns='scale',values='dauc').round(4).to_string())
for t in ('RF','Slide','DF'): print(t,'G* dAUC',round(eff(D,t,'T9+G*')['m'],4))
sel={}
for fam in ('sslope','relief','tpi'):
    q=P[(P.family==fam)&(P.type=='RF')].sort_values('scale'); best=q.dauc.max(); s=int(q[q.dauc>=best-0.001].scale.min()); sel[fam]=s
print('SELECTED (rockfall rule):',sel)
import json; json.dump(sel,open('outputs/benchmarks/selected_scales.json','w'))
