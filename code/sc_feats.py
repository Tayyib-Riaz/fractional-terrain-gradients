# Exact decomposition of the tempered fractional gradient into neighbourhood steepness and directional coherence.
#   K: kernel of (ell^-2 - Laplacian)^((alpha-1)/2), positive and integrable for alpha < 1 (Bessel potential)
#   G = |K * grad z|,  S = K * |grad z|,  C = G / S in [0, 1],  so that  G = S x C  cell by cell.
import sys, numpy as np
sys.path.insert(0, 'code'); import fops
def decompose(z, h, alpha=0.6, ell=250.0, valid=None, P=None):
    zf = fops._fill(z, valid if valid is not None else np.isfinite(z))
    if P is None: P = int(max(128, min(4 * ell / h, 512)))
    zp = np.pad(zf, P, mode='reflect'); KX, KY, K = fops._wavenumbers(zp.shape, h); F = np.fft.fft2(zp)
    gx = np.real(np.fft.ifft2(1j * KX * F)); gy = np.real(np.fft.ifft2(1j * KY * F)); del F
    m = (K ** 2 + ell ** -2) ** ((alpha - 1.0) / 2)                      # value at k = 0 kept: ell^(1-alpha)
    bx = np.real(np.fft.ifft2(m * np.fft.fft2(gx))); by = np.real(np.fft.ifft2(m * np.fft.fft2(gy)))
    S = np.real(np.fft.ifft2(m * np.fft.fft2(np.hypot(gx, gy)))); G = np.hypot(bx, by)
    c = lambda a: a[P:-P, P:-P]
    return c(G), c(S), c(G) / np.maximum(c(S), 1e-30)
if __name__ == '__main__':
    for tag in sys.argv[1:]:
        d = np.load(f'rep/{tag}_stack.npz'); z = d['elevation'].astype(float); h = float(d['h']); m = d['mask']
        G, S, C = decompose(z, h)
        ref = np.load(f'rep/{tag}_v3.npz')['tgrad_0.6_250']; ok = m & np.isfinite(ref)
        print(tag, 'C range in domain %.4f-%.4f' % (C[m].min(), C[m].max()), '| share C>1: %.2e' % (C[m] > 1 + 1e-9).mean(), '| max |G - S*C| %.1e' % np.abs(G - S * C)[m].max(),
              '| r(G, stored tempered) %.6f' % np.corrcoef(G[ok], ref[ok])[0, 1], '| r(S,C) %.2f r(G,S) %.2f r(G,C) %.2f' % (np.corrcoef(S[m], C[m])[0, 1], np.corrcoef(G[m], S[m])[0, 1], np.corrcoef(G[m], C[m])[0, 1]), flush=True)
        np.savez_compressed(f'rep/{tag}_sc.npz', sc_G=G.astype(np.float32), sc_S=S.astype(np.float32), sc_C=C.astype(np.float32))
