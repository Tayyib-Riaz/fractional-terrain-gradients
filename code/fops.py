"""Corrected fractional terrain operators.

riesz_grad : isotropic Riesz fractional gradient  grad (-Delta)^{(alpha-1)/2} z,  symbol i k |k|^{alpha-1}
             (alpha=1 -> ordinary gradient; zero on constants; exactly rotation-equivariant)
frac_lap   : fractional Laplacian (-Delta)^{alpha/2} z, symbol |k|^alpha
riesz_grad_trunc : spatial-domain form for 0<alpha<1: Riesz potential I_s of the gradient, s=1-alpha,
             kernel c_s r^{s-2} truncated at radius R (explicit memory length); acts on grad z so constants give 0.
"""
import numpy as np
from math import gamma, pi, sqrt
from scipy.ndimage import distance_transform_edt

def _fill(z, valid):
    if valid is None or valid.all(): return z.astype(float)
    idx = distance_transform_edt(~valid, return_distances=False, return_indices=True)
    return z[tuple(idx)].astype(float)

def _wavenumbers(shape, h):
    Hp, Wp = shape
    ky = np.fft.fftfreq(Hp, d=h) * 2 * np.pi; kx = np.fft.fftfreq(Wp, d=h) * 2 * np.pi
    if Hp % 2 == 0: ky_odd = ky.copy(); ky_odd[Hp // 2] = 0.0   # Nyquist of an odd-order symbol set to 0 (keeps output real)
    else: ky_odd = ky
    if Wp % 2 == 0: kx_odd = kx.copy(); kx_odd[Wp // 2] = 0.0
    else: kx_odd = kx
    KX, KY = np.meshgrid(kx, ky); KXo, KYo = np.meshgrid(kx_odd, ky_odd)
    K = np.hypot(KX, KY); return KXo, KYo, K

def riesz_grad(z, h, alphas, valid=None, P=128, periodic=False, components=False):
    zf = _fill(z, valid)
    zp = zf if periodic else np.pad(zf, P, mode='reflect')
    KXo, KYo, K = _wavenumbers(zp.shape, h); F = np.fft.fft2(zp); Ks = K.copy(); Ks[0, 0] = 1.0
    out = {}
    for a in alphas:
        m = Ks ** (a - 1.0); m[0, 0] = 0.0
        gx = np.real(np.fft.ifft2(1j * KXo * m * F)); gy = np.real(np.fft.ifft2(1j * KYo * m * F))
        if not periodic: gx = gx[P:-P, P:-P]; gy = gy[P:-P, P:-P]
        g = np.hypot(gx, gy)
        if valid is not None: g = np.where(valid, g, np.nan)
        out[a] = (g, gx, gy) if components else g
    return out

def frac_lap(z, h, alphas, valid=None, P=128, periodic=False):
    zf = _fill(z, valid); zp = zf if periodic else np.pad(zf, P, mode='reflect')
    _, _, K = _wavenumbers(zp.shape, h); F = np.fft.fft2(zp); out = {}
    for a in alphas:
        l = np.real(np.fft.ifft2(K ** a * F))
        if not periodic: l = l[P:-P, P:-P]
        if valid is not None: l = np.where(valid, l, np.nan)
        out[a] = l
    return out

def riesz_kernel(alpha, h, R):
    """Truncated Riesz-potential kernel (cell weights) for s = 1 - alpha, 0 < alpha < 1."""
    s = 1.0 - alpha; c = gamma((2 - s) / 2) / (pi * 2 ** s * gamma(s / 2))
    n = int(np.ceil(R / h)); y, x = np.mgrid[-n:n + 1, -n:n + 1] * h; r = np.hypot(x, y)
    k = np.zeros_like(r); m = (r > 0) & (r <= R); k[m] = c * r[m] ** (s - 2) * h * h
    a0 = h / sqrt(pi); k[n, n] = c * 2 * pi * a0 ** s / s          # singular centre cell: integral over equal-area disc
    return k

def riesz_grad_trunc(z, h, alpha, R, valid=None, periodic=False):
    zf = _fill(z, valid); n = int(np.ceil(R / h)); P = n + 8
    zp = zf if periodic else np.pad(zf, P, mode='reflect')
    if periodic:
        gy, gx = (np.roll(zp, -1, 0) - np.roll(zp, 1, 0)) / (2 * h) * -1, (np.roll(zp, -1, 1) - np.roll(zp, 1, 1)) / (2 * h)
    else:
        gy, gx = np.gradient(zp, h); gy = -gy  # rows increase southward; sign irrelevant for magnitude
    ker = riesz_kernel(alpha, h, R); Hp, Wp = zp.shape
    if periodic:
        kn = ker.shape[0] // 2; kp = np.zeros((Hp, Wp)); ys = (np.arange(-kn, kn + 1)) % Hp; xs = (np.arange(-kn, kn + 1)) % Wp
        np.add.at(kp, (ys[:, None], xs[None, :]), ker)
        Fk = np.fft.fft2(kp); cx = np.real(np.fft.ifft2(np.fft.fft2(gx) * Fk)); cy = np.real(np.fft.ifft2(np.fft.fft2(gy) * Fk))
    else:
        from scipy.signal import fftconvolve
        cx = fftconvolve(gx, ker, mode='same')[P:-P, P:-P]; cy = fftconvolve(gy, ker, mode='same')[P:-P, P:-P]
    g = np.hypot(cx, cy)
    if valid is not None: g = np.where(valid, g, np.nan)
    return g

def weyl_grad_old(z, h, alphas, valid=None, P=128):
    """The v1/v2 operator: one-sided Weyl derivatives (i k_x)^a, (i k_y)^a. Kept only to document its defects."""
    zf = _fill(z, valid); zp = np.pad(zf, P, mode='reflect'); Hp, Wp = zp.shape
    ky = np.fft.fftfreq(Hp, d=h) * 2 * np.pi; kx = np.fft.fftfreq(Wp, d=h) * 2 * np.pi; KX, KY = np.meshgrid(kx, ky); F = np.fft.fft2(zp)
    return {a: np.hypot(np.real(np.fft.ifft2((1j * KX) ** a * F)), np.real(np.fft.ifft2((1j * KY) ** a * F)))[P:-P, P:-P] for a in alphas}

def gl_weights(a, K):
    w = np.ones(K + 1)
    for k in range(1, K + 1): w[k] = w[k - 1] * (k - 1 - a) / k
    return w

def tempered_grad(z, h, alphas, ell, valid=None, P=None, periodic=False):
    """Tempered (Bessel-potential) fractional gradient  grad (ell^-2 - Delta)^{(alpha-1)/2} z,
    symbol i k (|k|^2 + ell^-2)^{(alpha-1)/2}. ell = memory length (m); ell=inf gives riesz_grad.
    Normalised by ell^{(alpha-1)}... not applied: tree models are invariant to the constant factor."""
    zf = _fill(z, valid)
    if P is None: P = int(max(128, min(4 * ell / h if np.isfinite(ell) else 128, 512)))
    zp = zf if periodic else np.pad(zf, P, mode='reflect')
    KXo, KYo, K = _wavenumbers(zp.shape, h); F = np.fft.fft2(zp); e2 = 0.0 if not np.isfinite(ell) else ell ** -2
    out = {}
    for a in alphas:
        base = K ** 2 + e2; base[0, 0] = base[0, 0] if e2 > 0 else 1.0
        m = base ** ((a - 1.0) / 2); m[0, 0] = 0.0
        gx = np.real(np.fft.ifft2(1j * KXo * m * F)); gy = np.real(np.fft.ifft2(1j * KYo * m * F))
        if not periodic: gx = gx[P:-P, P:-P]; gy = gy[P:-P, P:-P]
        g = np.hypot(gx, gy)
        if valid is not None: g = np.where(valid, g, np.nan)
        out[a] = g
    return out
