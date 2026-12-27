# Figure: workflow of the study (data and baseline, then the four parts of the analysis)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({'font.family': 'DejaVu Sans'})
INK = '#1d1d1b'; GR = '#5f6368'; HEAD = '#1f5c8f'; FILL = '#f4f6f8'
fig = plt.figure(figsize=(7.4, 4.9), dpi=300); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis('off')
def box(x, y, w, h, title, items, sec):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.2', fc=FILL, ec=GR, lw=0.9))
    ax.add_patch(FancyBboxPatch((x, y + h - 9), w, 9, boxstyle='round,pad=0,rounding_size=1.2', fc=HEAD, ec=HEAD, lw=0.9))
    ax.text(x + w / 2, y + h - 4.5, title, ha='center', va='center', fontsize=9.0, fontweight='bold', color='white')
    ax.text(x + w / 2, y + 2.9, sec, ha='center', va='center', fontsize=8.2, color=GR, style='italic')
    yy = y + h - 14.5
    for it in items:
        ls = it.split('\n'); ax.text(x + 1.5, yy, '•', ha='left', va='center', fontsize=8.8, color=INK)
        for l in ls: ax.text(x + 3.6, yy, l, ha='left', va='center', fontsize=8.6, color=INK); yy -= 4.3
        yy -= 1.7
# data and baseline
ax.add_patch(FancyBboxPatch((14, 84), 72, 12, boxstyle='round,pad=0,rounding_size=1.2', fc='white', ec=GR, lw=0.9))
ax.text(50, 92.2, 'Data and baseline', ha='center', va='center', fontsize=9.8, fontweight='bold', color=INK)
ax.text(50, 87.3, 'Six landslide inventories and DEMs  •  nine terrain attributes (T9)', ha='center', va='center', fontsize=8.8, color=INK)
X = [1.5, 26.2, 50.9, 75.6]; Wd = 22.9; Y = 12; H = 61
box(X[0], Y, Wd, H, '1  Framework', ['Riesz fractional\ngradient (spectral)', 'Six verification\ntests', 'Order as wavelength\nweighting'], 'Sections 3.2–3.3, 4.1')
box(X[1], Y, Wd, H, '2  Terrain information', ['Synthetic surfaces', 'Spectra of six DEMs', 'Steepness–coherence\ndecomposition', 'Overlap with conven-\ntional attributes'], 'Sections 3.8, 4.2')
box(X[2], Y, Wd, H, '3  Prediction', ['Order selected in\none region', 'Fixed order in five\nexternal regions', 'Spatial block cross-\nvalidation, pooling', 'Slope and conven-\ntional controls'], 'Sections 3.4–3.7, 4.3')
box(X[3], Y, Wd, H, '4  Stability', ['Order and scale\nprofiles', 'Boundary treatment', 'DEM resolution\nand domain', 'Block size'], 'Sections 3.6, 4.4')
ax.plot([50, 50], [84, 78], color=GR, lw=1.1); ax.plot([X[0] + Wd / 2, X[3] + Wd / 2], [78, 78], color=GR, lw=1.1)
for x in X: ax.annotate('', xy=(x + Wd / 2, Y + H + 0.6), xytext=(x + Wd / 2, 78), arrowprops=dict(arrowstyle='-|>', color=GR, lw=1.1, mutation_scale=11))
ax.text(50, 6, 'Outcome: an interpretable attribute, its two components, and a benchmark of parameter sensitivity', ha='center', va='center', fontsize=8.8, color=INK)
fig.savefig('outputs/characterization/Fig_workflow.png', dpi=300, facecolor='white'); print('saved')
