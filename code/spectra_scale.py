# Terrain power spectra and energy spectra of the fractional gradient, |k|^(2 alpha) |z^|^2; characteristic wavelengths
import sys, numpy as np, pandas as pd
sys.path.insert(0, 'code'); import fops
from scipy.ndimage import distance_transform_edt
REG = {'Muzaffarabad': ['mz12'], 'Neelum': ['nv30'], 'Rainier': ['waR10'], 'Thurston': ['waT10'], 'Denmark': ['dkA', 'dkB', 'dkC', 'dkD'], 'Wenchuan': ['wc']}
edges = np.logspace(np.log10(1 / 20000), np.log10(1 / 20), 61); rows = []; spec = {}
for reg, tags in REG.items():
    E = {a: np.zeros(60) for a in (0.4, 0.6, 0.8, 1.0)}; Pz = np.zeros(60); hh = None
    for t in tags:
        d = np.load(f'rep/{t}_stack.npz'); z = d['elevation'].astype(float); h = float(d['h']); hh = h; v = np.isfinite(z)
        z = z[tuple(distance_transform_edt(~v, return_distances=False, return_indices=True))]
        H, W = z.shape; yy, xx = np.mgrid[0:H, 0:W]; A = np.c_[xx.ravel(), yy.ravel(), np.ones(H * W)]; co = np.linalg.lstsq(A[::97], z.ravel()[::97], rcond=None)[0]
        z = (z - (A @ co).reshape(H, W)) * np.outer(np.hanning(H), np.hanning(W))
        P2 = np.abs(np.fft.rfft2(z)) ** 2; fy = np.fft.fftfreq(H, h)[:, None]; fx = np.fft.rfftfreq(W, h)[None, :]; f = np.hypot(fy, fx)   # cycles per metre
        idx = np.digitize(f.ravel(), edges) - 1; ok = (idx >= 0) & (idx < 60); w = np.where(fx > 0, 2.0, 1.0) * np.ones_like(f)
        Pz += np.bincount(idx[ok], (P2 * w).ravel()[ok], 60) / (H * W)
        for a in E: E[a] += np.bincount(idx[ok], (P2 * w * (2 * np.pi * np.maximum(f, 1e-12)) ** (2 * a)).ravel()[ok], 60) / (H * W)
    lam = 1 / np.sqrt(edges[:-1] * edges[1:]); spec[reg] = (lam, Pz, E)
    r = dict(region=reg, grid_m=hh)
    use = lam <= 5000
    for a in E:
        e = E[a][use]; c = np.cumsum(e[::-1])[::-1] / e.sum()          # share of energy at wavelengths >= lam
        l = lam[use]; q = lambda s: float(np.exp(np.interp(s, c[::-1], np.log(l[::-1]))))
        r[f'lam25_a{a}'] = q(0.75); r[f'lam50_a{a}'] = q(0.5); r[f'lam75_a{a}'] = q(0.25)
    k = (lam > 200) & (lam < 2000); r['beta'] = -np.polyfit(np.log(1 / lam[k]), np.log(Pz[k] / (1 / lam[k])), 1)[0]   # slope of the radial power spectral density
    rows.append(r)
T = pd.DataFrame(rows); T['gauss_sigma_m'] = [np.nan, 140, 70, 25, 25, 100]; T.to_csv('outputs/characterization/spectra_scale.csv', index=False)
np.savez('outputs/characterization/spectra.npz', **{f'{r}_{k}': v for r, (lam, Pz, E) in spec.items() for k, v in (('lam', lam), ('Pz', Pz), ('E06', E[0.6]), ('E10', E[1.0]))})
pd.set_option('display.width', 220); print(T.round(1).to_string(index=False))
