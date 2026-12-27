# Synthetic terrain experiments: observation points with identical local slope (30 deg) and different surrounding geometry
import sys, numpy as np, pandas as pd
sys.path.insert(0, 'code'); import fops
from scipy.ndimage import gaussian_filter
h = 10.0; nx = 1600; ny = 64; x = (np.arange(nx) - nx // 2) * h; tb = np.tan(np.radians(30)); AL = (0.4, 0.6, 0.8, 1.0); i0 = nx // 2
def attrs(zx, i):
    z = np.tile(zx, (ny, 1)); g = fops.riesz_grad(z, h, AL, P=256)
    gy, gx = np.gradient(z, h); ss = np.hypot(gaussian_filter(gx, 100 / h, mode='nearest'), gaussian_filter(gy, 100 / h, mode='nearest'))
    loc = np.degrees(np.arctan(np.hypot(gx, gy)[ny // 2, i]))
    return {**{f'G{a}': g[a][ny // 2, i] for a in AL}, 'SS100': ss[ny // 2, i], 'local_slope_deg': loc}
rows = []; prof = {}
for L in (50, 100, 200, 400, 800, 1600):                                   # (a) planar face of length L between two flats
    zx = np.clip(x, -L / 2, L / 2) * tb; rows.append(dict(case='a face length', par=L, **attrs(zx, i0))); prof[('a', L)] = zx
for c in (-0.8, -0.4, 0.0, 0.4, 0.8):                                         # (b) concave to convex hillslope of 500 m with the same mean slope
    xc = np.clip(x, -250, 250); zx = tb * (xc + c * xc ** 2 / 500.0)                # local slope tb (1 + c x / 250): 30 deg at the midpoint
    zx = zx - np.where(x < -250, 0, 0); rows.append(dict(case='b profile shape', par=c, **attrs(zx, i0))); prof[('b', c)] = zx
for dd in (20, 50, 100, 200, 400, 800):                                    # (c) symmetric ridge, point at distance d from the crest
    zx = -tb * np.clip(np.abs(x), 0, 1500); rows.append(dict(case='c distance from crest', par=dd, **attrs(zx, i0 + int(dd / h)))); prof[('c', dd)] = zx
for lam in (100, 200, 400, 800, 1600):                                     # (d) sinusoid, same maximum slope at the point
    zx = tb * lam / (2 * np.pi) * np.sin(2 * np.pi * x / lam); rows.append(dict(case='d wavelength', par=lam, **attrs(zx, i0))); prof[('d', lam)] = zx
T = pd.DataFrame(rows); T.to_csv('outputs/characterization/synthetic_terrain.csv', index=False); np.savez('outputs/characterization/synthetic_profiles.npz', x=x, **{f'{k[0]}_{k[1]}': v for k, v in prof.items()})
pd.set_option('display.width', 200); print(T.round(4).to_string(index=False))
d = T[T.case == 'd wavelength'].set_index('par'); print('sinusoid: G0.6(1000-equivalent check) ratio 1600/100 =', round(d.loc[1600, 'G0.6'] / d.loc[100, 'G0.6'], 3), 'theory', round(16 ** 0.4, 3))
