import glob, numpy as np, pandas as pd
from scipy import stats
R = 0.28; rows = []
def st(d):
    d = d.dropna().values; n = len(d); m = d.mean(); se = d.std(ddof=1) * np.sqrt(1 / n + R); return m, (2 * stats.t.sf(abs(m / se), n - 1) if se > 0 else 1.0)
for reg, nm in (('mz12', 'Muzaffarabad'), ('nv30', 'Neelum'), ('waR10', 'Rainier')):
    full = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'rep/v3_{reg}_rf_r?.csv'))])
    for t in ('RF', 'Slide', 'DF'):
        r = dict(region=nm, type=t); g = lambda A, s: A[(A.type == t) & (A.set == s)].drop_duplicates('run').set_index('run').auc
        if len(g(full, 'T9')) == 0: continue
        r['base_full'] = g(full, 'T9').mean(); r['gain_full'], r['p_full'] = st(g(full, 'T9+G*') - g(full, 'T9'))
        for part in ('upper', 'lower'):
            fs = sorted(glob.glob(f'rep/src_{reg}_{part}_r?.csv'))
            if len(fs) < 2: continue
            A = pd.concat([pd.read_csv(f) for f in fs]); r[f'base_{part}'] = g(A, 'T9').mean(); r[f'gain_{part}'], r[f'p_{part}'] = st(g(A, 'T9+G*') - g(A, 'T9')); r[f'n_{part}'] = len(g(A, 'T9'))
        rows.append(r)
T = pd.DataFrame(rows); T.to_csv('outputs/characterization/source_areas.csv', index=False); pd.set_option('display.width', 220); print(T.round(3).to_string(index=False))
