# Benjamini-Hochberg adjustment of the 42 regional transferability contrasts (Table S13)
import numpy as np, pandas as pd
from scipy import stats
T = pd.read_csv('outputs/benchmarks/transfer_contrast_by_region.csv'); rows = []
for _, r in T.iterrows():
    for fam in ('Smoothed slope', 'Local relief', 'TPI'):
        t = r[f'D {fam}'] / r[f'D {fam} se']
        rows.append(dict(region=r.region, type=r.type, family=fam, D=r[f'D {fam}'], p=2 * stats.t.sf(abs(t), r.n - 1)))
P = pd.DataFrame(rows).sort_values('p').reset_index(drop=True); m = len(P)
P['p_bh'] = (P.p * m / (np.arange(m) + 1))[::-1].cummin()[::-1].clip(upper=1)
P.to_csv('outputs/benchmarks/transfer_contrast_fdr.csv', index=False)
print(f'{m} contrasts: {(P.D > 0).sum()} positive; unadjusted p < 0.05: {(P.p < 0.05).sum()}; BH-adjusted p < 0.05: {(P.p_bh < 0.05).sum()}; smallest adjusted p = {P.p_bh.min():.3f}')
