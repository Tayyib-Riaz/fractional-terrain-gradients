# Steepness S and coherence C of landslide cells against background cells of the same local slope class (5 deg)
import pickle, numpy as np, pandas as pd
rows = []
for tag, name in (('mz12', 'Muzaffarabad'), ('nv30', 'Neelum'), ('waR10', 'Rainier')):
    d = np.load(f'rep/{tag}_stack.npz'); m = d['mask'].ravel(); sl = d['slope'].ravel(); sc = np.load(f'rep/{tag}_sc.npz'); lab = d['lab_any'].ravel()
    cls = np.floor(sl / 5).astype(int); bg = m & ~lab & (sl >= 10) & (sl < 50)
    V = {k: sc['sc_' + k].ravel() for k in ('S', 'C', 'G')}
    mu = {k: pd.Series(V[k][bg]).groupby(cls[bg]).agg(['mean', 'std']) for k in V}
    cells = {}
    for p in pickle.load(open(f'rep/{tag}_polys.pkl', 'rb')):
        c = p['cells'][m[p['cells']]]; cells.setdefault(p['type'], []).append(c)
    for t, cc in cells.items():
        c = np.concatenate(cc); c = c[(sl[c] >= 10) & (sl[c] < 50)]
        if len(c) < 200: continue
        r = dict(region=name, type=t, cells=len(c))
        for k in V: r[k] = float(np.mean((V[k][c] - mu[k]['mean'].reindex(cls[c]).values) / mu[k]['std'].reindex(cls[c]).values))
        rows.append(r)
T = pd.DataFrame(rows); T.to_csv('outputs/characterization/sc_matched_slope.csv', index=False); print(T.round(2).to_string(index=False))
