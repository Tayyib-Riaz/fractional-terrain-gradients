# Steepness / coherence experiment: gains over T9 by region and type, with corrected intervals
import glob, numpy as np, pandas as pd
from scipy import stats
R = 0.28; RN = {'mz12': 'Muzaffarabad', 'nv30': 'Neelum', 'waR10': 'Rainier', 'waT10': 'Thurston', 'dk': 'Denmark', 'wc': 'Wenchuan'}; rows = []
def st(d):
    d = d.dropna().values; n = len(d); m = d.mean(); se = d.std(ddof=1) * np.sqrt(1 / n + R); return m, (2 * stats.t.sf(abs(m / se), n - 1) if se > 0 else 1.0), n
for reg in RN:
    fs = sorted(glob.glob(f'rep/sc_{reg}_r?.csv'))
    if not fs: continue
    A = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'rep/v3_{reg}_rf_r?.csv'))] + [pd.read_csv(f) for f in fs])
    for t in ('RF', 'Slide', 'DF', 'Spread'):
        g = lambda s: A[(A.type == t) & (A.set == s)].drop_duplicates('run').set_index('run').auc
        if len(g('T9+S')) == 0: continue
        runs = g('T9+S').index; b = g('T9').reindex(runs); r = dict(region=RN[reg], type=t, n=len(runs), base=b.mean())
        for s in ('T9+G*', 'T9+Gt', 'T9+S', 'T9+C', 'T9+S+C'):
            m, p, n = st(g(s).reindex(runs) - b); r[s[3:]] = m; r['p_' + s[3:]] = p
        m, p, n = st(g('T9+S+C') - g('T9+S')); r['C_after_S'] = m; r['p_C_after_S'] = p
        m, p, n = st(g('T9+Gt').reindex(runs) - g('T9+S')); r['Gt_minus_S'] = m; r['p_Gt_minus_S'] = p
        rows.append(r)
T = pd.DataFrame(rows); T.to_csv('outputs/characterization/steepness_coherence.csv', index=False)
pd.set_option('display.width', 250); print(T[['region', 'type', 'n', 'base', 'G*', 'Gt', 'S', 'C', 'S+C', 'C_after_S', 'p_C_after_S', 'Gt_minus_S', 'p_Gt_minus_S']].round(3).to_string(index=False))
