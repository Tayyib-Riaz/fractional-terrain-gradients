# Figure: response of the fractional gradient to surrounding geometry at points of identical local slope (30 deg)
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 13, 'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.8})
T = pd.read_csv('outputs/characterization/synthetic_terrain.csv'); Z = np.load('outputs/characterization/synthetic_profiles.npz'); x = Z['x']
COL = {'G0.4': '#9ecae1', 'G0.6': '#4292c6', 'G0.8': '#08519c', 'G1.0': '#08306b', 'SS100': '#d95f02'}
LAB = {'G0.4': 'α = 0.4', 'G0.6': 'α = 0.6', 'G0.8': 'α = 0.8', 'G1.0': 'α = 1 (slope)', 'SS100': 'Gaussian slope, σ = 100 m'}
CASES = [('a face length', 'a', 'Planar face of length L', 'Face length L (m)', [100, 400, 1600], 1600, True, 900),
         ('b profile shape', 'b', 'Concave to convex hillslope', 'Shape (− concave, + convex)', [-0.8, 0.0, 0.8], 0.0, False, 400),
         ('c distance from crest', 'c', 'Symmetric ridge', 'Distance from crest (m)', None, 800, True, 1000),
         ('d wavelength', 'd', 'Undulating surface', 'Wavelength (m)', [200, 800], 1600, True, 900)]
fig, ax = plt.subplots(2, 4, figsize=(17, 8.2), gridspec_kw={'height_ratios': [0.8, 1.25], 'hspace': 0.38, 'wspace': 0.3})
for j, (case, key, title, xl, show, ref, logx, half) in enumerate(CASES):
    a = ax[0, j]; d = T[T.case == case].sort_values('par')
    if key == 'c':
        zx = Z['c_20']; a.plot(x, zx - zx.min(), color='#444', lw=2)
        for dd in (20, 100, 400): a.plot(dd, np.interp(dd, x, zx - zx.min()), 'o', ms=8, color='#d95f02', mec='white')
    else:
        for s, g in zip(show, ('#bbbbbb', '#888888', '#333333')):
            zx = Z[f'{key}_{s}']; a.plot(x, zx - np.interp(0, x, zx), color=g, lw=2)
        a.plot(0, 0, 'o', ms=8, color='#d95f02', mec='white')
    a.set_xlim(-half, half); a.set_title(f'({key}) {title}', fontsize=13.5, loc='left'); a.set_xlabel('Distance (m)'); a.set_ylabel('Elevation (m)' if j == 0 else '')
    b = ax[1, j]
    for k in COL:
        y = d[k].values / d.loc[d.par == ref, k].values[0]
        b.plot(d.par, y, '-o' if k != 'SS100' else '--s', color=COL[k], lw=2.4, ms=6.5, label=LAB[k])
    if logx:
        b.set_xscale('log'); b.set_xticks(list(d.par)); b.set_xticklabels([f'{int(v)}' for v in d.par], fontsize=11.5); b.minorticks_off()
    b.set_ylim(0, 1.25); b.axhline(1, color='#999', lw=0.8, ls=':'); b.set_xlabel(xl); b.set_ylabel('Attribute relative to reference' if j == 0 else ''); b.grid(axis='y', color='#eee', lw=0.8)
h, l = ax[1, 0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=5, frameon=False, fontsize=13.5, bbox_to_anchor=(0.5, -0.01))
fig.subplots_adjust(bottom=0.15, top=0.94, left=0.055, right=0.99)
fig.savefig('outputs/characterization/Fig_synthetic_terrain.png', dpi=200); print('saved')
