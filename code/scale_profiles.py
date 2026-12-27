# External scale-response profiles of the conventional attributes and the order profile on the same evaluations
import sys, glob, json, numpy as np, pandas as pd
RN = {'nv30': 'Neelum Valley', 'waR10': 'Mount Rainier', 'waT10': 'Thurston bluffs', 'dk': 'Denmark', 'wc': 'Wenchuan'}; NM = {'RF': 'Rockfall', 'Slide': 'Slide', 'DF': 'Flow', 'Spread': 'Spread'}
SC = (25, 50, 100, 250, 500, 1000); AL = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9); FAM = (('sslope', 'SS', 'Smoothed slope'), ('relief', 'RL', 'Local relief'), ('tpi', 'TPI', 'Topographic position')); rows = []
f4 = lambda v: f'{v:+.4f}'.replace('-', '−') if abs(v) >= 5e-5 else '0.0000'
for reg in RN:
    fs = sorted(glob.glob(f'rep/scl_{reg}_r?.csv'))
    if not fs: continue
    S = pd.concat([pd.read_csv(f) for f in fs]); F = pd.read_csv(f'rep/v4_{reg}_rf_fixed_fixscale.csv'); A = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'rep/v4_{reg}_rf_fixed_alpha*.csv'))]).drop_duplicates(['run', 'type', 'set'])
    O = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'rep/v3_{reg}_rf_r?.csv'))])
    for t in ('RF', 'Slide', 'DF', 'Spread'):
        g = lambda Dd, s: Dd[(Dd.type == t) & (Dd.set == s)].drop_duplicates('run').set_index('run').auc
        runs = g(S, 'T9+sslope100').index
        if len(runs) == 0: continue
        b = g(O, 'T9').reindex(runs); r = dict(region=RN[reg], type=NM[t], n=int(b.notna().sum()))
        for fam, short, nm in FAM:
            v = {sc: ((g(F, f'T9+{short}50') if sc == 50 else g(S, f'T9+{fam}{sc}')).reindex(runs) - b).mean() for sc in SC}
            best = max(SC, key=lambda s: v[s]); r[f'{fam}_best'] = best; r[f'{fam}_loss'] = v[50] - v[best]; r[f'{fam}_range'] = max(v.values()) - min(v.values())
        v = {a: ((g(A, 'T9+G*') if a == 0.6 else g(A, f'T9+r{a}')).reindex(runs) - b).mean() for a in AL}
        best = max(AL, key=lambda a: v[a]); r['order_best'] = best; r['order_loss'] = v[0.6] - v[best]; r['order_range'] = max(v.values()) - min(v.values()); rows.append(r)
T = pd.DataFrame(rows); T.to_csv('outputs/characterization/scale_profiles.csv', index=False); pd.set_option('display.width', 250); print(T.round(4).to_string(index=False))
k = len(T); summ = {}
for key in ('sslope', 'relief', 'tpi', 'order'):
    l = -T[f'{key}_loss']; summ[key] = dict(med=float(l.median()), mx=float(l.max()), n1=int((l <= 0.001).sum()), rng=float(T[f'{key}_range'].median()), rngmax=float(T[f'{key}_range'].max()))
print(k, summ)
json.dump(dict(k=k, regions=sorted(set(T.region)), summ=summ), open('outputs/characterization/scale_summary.json', 'w'))
rowsT = [[r.region, r.type, str(r.n)] + sum([[f'{int(r[f"{f}_best"])} m', f4(r[f'{f}_loss']), f'{r[f"{f}_range"]:.4f}'] for f in ('sslope', 'relief', 'tpi')], []) + [f'{r.order_best}', f4(r.order_loss), f'{r.order_range:.4f}'] for _, r in T.iterrows()]
json.dump(dict(caption='Scale-response profiles of the conventional attributes in the external regions and the order profile on the same evaluations (Random Forest, up to 10 evaluations). For each conventional family: the scale among 25, 50, 100, 250, 500 and 1,000 m with the largest mean gain over T9, and the gain at the fixed 50 m scale minus that largest gain. For the fractional order: the best order among 0.4 to 0.9 and the gain at α = 0.6 minus the largest gain. Range: the largest minus the smallest mean gain over the six scales or the six orders. Slope: Gaussian-smoothed slope; Relief: local relief; TPI: topographic position.',
               header=['Region', 'Type', 'n', 'Slope: best', '50 m − best', 'Range', 'Relief: best', '50 m − best', 'Range', 'TPI: best', '50 m − best', 'Range', 'Order: best α', '0.6 − best', 'Range'],
               rows=rowsT, rel=[1.5, 1.15, 0.45, 0.95, 1.0, 0.95, 0.95, 1.0, 0.95, 0.95, 1.0, 0.95, 0.9, 1.0, 0.95]), open('outputs/characterization/scale_table.json', 'w', encoding='utf-8'), ensure_ascii=False)
