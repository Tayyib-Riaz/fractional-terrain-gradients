# How much of G0.6 is reproduced by conventional multiscale attributes (domain cells; rank-transformed linear fit and Random Forest fit)
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestRegressor
rows = []; rng = np.random.default_rng(0)
for tag, name in (('nv30', 'Neelum'), ('waR10', 'Rainier'), ('wc', 'Wenchuan'), ('waT10', 'Thurston')):
    d = np.load(f'rep/{tag}_stack.npz'); m = d['mask'].ravel(); v = np.load(f'rep/{tag}_v3.npz'); idx = rng.choice(np.flatnonzero(m), 60000, replace=False)
    g = v['rgrad_0.6'].ravel()[idx]; SC = (25, 50, 100, 250, 500, 1000); r = dict(region=name)
    fam = {f: np.c_[[v[f'{f}_{s}'].ravel()[idx] for s in SC]].T for f in ('sslope', 'relief', 'tpi')}; X = np.c_[d['slope'].ravel()[idx], fam['sslope'], fam['relief'], fam['tpi']]
    ok = np.isfinite(g) & np.isfinite(X).all(1); g = g[ok]; X = X[ok]; fam = {k: a[ok] for k, a in fam.items()}
    r['r2_local_slope'] = np.corrcoef(rankdata(g), rankdata(X[:, 0]))[0, 1] ** 2
    for f in fam: r[f'best_r2_{f}'] = max(np.corrcoef(rankdata(g), rankdata(fam[f][:, j]))[0, 1] ** 2 for j in range(6)); r[f'best_scale_{f}'] = SC[int(np.argmax([np.corrcoef(rankdata(g), rankdata(fam[f][:, j]))[0, 1] ** 2 for j in range(6)]))]
    h = len(g) // 2; rf = RandomForestRegressor(100, min_samples_leaf=5, n_jobs=1, random_state=0).fit(X[:h], g[:h]); p = rf.predict(X[h:])
    r['r2_all_conventional_holdout'] = 1 - ((g[h:] - p) ** 2).sum() / ((g[h:] - g[h:].mean()) ** 2).sum(); rows.append(r)
T = pd.DataFrame(rows); T.to_csv('outputs/characterization/overlap_conventional.csv', index=False); pd.set_option('display.width', 220); print(T.round(2).to_string(index=False))
