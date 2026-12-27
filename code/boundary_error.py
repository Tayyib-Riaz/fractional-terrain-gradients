# Error of the fractional gradient caused by boundary extrapolation, by distance from the DEM boundary (Muzaffarabad)
import sys, numpy as np, pandas as pd; sys.path.insert(0, 'code'); import fops as F
from PIL import Image; Image.MAX_IMAGE_PIXELS = None
from scipy.ndimage import map_coordinates, distance_transform_edt
scene = 'uploads/AP_19104_FBD_F0670_RT1.dem.tif'   # adjacent ALOS PALSAR RTC scene, see data/README.md; h = 12.5; M = 6000; pc = int(np.ceil(M / h)) + 8
S = np.load('rep/mz12_stack.npz'); z = S['elevation'].astype(float); mask = S['mask']; H, W = mask.shape; X, Y = S['X'], S['Y']
im = Image.open(scene); tp = im.tag_v2.get(33922); a = np.asarray(im).astype(float); a[a <= 0] = np.nan; x0, y0 = tp[3], tp[4]
Xe = X[0] + np.arange(-pc, W + pc) * h; Ye = Y[0] - np.arange(-pc, H + pc) * h
cc = (Xe - (x0 + h / 2)) / h; rr = ((y0 - h / 2) - Ye) / h; R, C = np.meshgrid(rr, cc, indexing='ij'); inner = (slice(pc, pc + H), slice(pc, pc + W))
best = None
for dy in np.arange(-1.5, 1.51, 0.25):
    for dx in np.arange(-1.5, 1.51, 0.25):
        s = map_coordinates(a, [R[inner] + dy, C[inner] + dx], order=1, mode='nearest'); e = (s - z)[mask]; v = (np.nanstd(e), dy, dx, np.nanmean(e))
        if best is None or v < best: best = v
sd, dy, dx, bias = best; print(f'co-registration residual sd {sd:.2f} m')
sc = map_coordinates(np.nan_to_num(a, nan=0.0), [R + dy, C + dx], order=1, mode='nearest') - bias
me = np.zeros(sc.shape, bool); me[inner] = mask; dist = distance_transform_edt(~me) * h
ze = np.full(sc.shape, np.nan); ring = (dist <= M) & ~me; ze[ring] = sc[ring]; zi = ze[inner]; zi[mask] = z[mask]; ze[inner] = zi
AL = (0.4, 0.6, 0.8, 1.0); real = F.riesz_grad(ze, h, AL, valid=np.isfinite(ze)); zf = np.where(mask, z, np.nan); fill = F.riesz_grad(zf, h, AL, valid=mask)
din = distance_transform_edt(mask) * h; edges = [0, 100, 250, 500, 1000, 2000, 1e9]; rows = []
for lo, hi in zip(edges[:-1], edges[1:]):
    k = mask & (din > lo) & (din <= hi); r = dict(dist=f'{lo}-{int(hi) if hi < 1e8 else "max"}', cells=int(k.sum()))
    for al in AL:
        g1 = real[al][inner][k]; g0 = fill[al][k]; r[f'med_rel_err_{al}'] = float(np.median(np.abs(g0 - g1) / np.maximum(g1, 1e-9))); r[f'r_{al}'] = float(np.corrcoef(g0, g1)[0, 1])
    rows.append(r)
T = pd.DataFrame(rows); T.to_csv('outputs/characterization/boundary_error_by_distance.csv', index=False); pd.set_option('display.width', 220); print(T.round(3).to_string(index=False)); print('max inside distance (m):', din.max())
