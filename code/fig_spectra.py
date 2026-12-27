# Figure: cumulative energy of slope (alpha = 1) and of the fractional gradient (alpha = 0.6) against wavelength, six regions
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 13, 'axes.spines.top': False, 'axes.spines.right': False})
Z = np.load('outputs/characterization/spectra.npz'); R = ['Muzaffarabad', 'Neelum', 'Rainier', 'Thurston', 'Denmark', 'Wenchuan']; C = ['#0072B2', '#E69F00', '#009E73', '#D55E00', '#CC79A7', '#555555']
fig, ax = plt.subplots(1, 2, figsize=(14, 5.4), sharey=True)
for a, (k, t) in zip(ax, (('E10', '(a) Slope, α = 1'), ('E06', '(b) Fractional gradient, α = 0.6'))):
    for r, c in zip(R, C):
        lam = Z[r + '_lam']; e = Z[r + '_' + k]; u = lam <= 5000; cum = np.cumsum(e[u]) / e[u].sum()       # lam decreases with index: share at wavelengths >= lam
        a.plot(lam[u], cum, color=c, lw=2.4, label=r)
    a.set_xscale('log'); a.set_xlim(5000, 20); a.set_xticks([5000, 2000, 1000, 500, 200, 100, 50, 20]); a.set_xticklabels(['5000', '2000', '1000', '500', '200', '100', '50', '20']); a.minorticks_off()
    a.axhline(0.5, color='#999', lw=0.8, ls=':'); a.set_xlabel('Wavelength (m)'); a.set_title(t, loc='left', fontsize=14); a.grid(color='#eee')
ax[0].set_ylabel('Share of gradient energy at longer wavelengths'); ax[1].legend(frameon=False, fontsize=12.5, loc='lower right'); fig.tight_layout(); fig.savefig('outputs/characterization/Fig_spectra.png', dpi=200)
