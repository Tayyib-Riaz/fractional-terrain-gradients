# Figure: AUC gain from neighbourhood steepness S, directional coherence C, both, and their product (tempered G0.6)
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 13, 'axes.spines.top': False, 'axes.spines.right': False})
T = pd.read_csv('outputs/characterization/steepness_coherence.csv'); T = T[T.base < 0.90].reset_index(drop=True)
NM = {'RF': 'rockfall', 'Slide': 'slide', 'DF': 'flow', 'Spread': 'spread'}; lab = [f"{r}\n{NM[t]}" for r, t in zip(T.region, T.type)]
K = [('S', 'Steepness S', '#0072B2'), ('C', 'Coherence C', '#E69F00'), ('S+C', 'S and C', '#009E73'), ('Gt', 'Product G = S × C', '#555555')]
fig, ax = plt.subplots(figsize=(15, 5.6)); x = np.arange(len(T)); w = 0.2
for j, (k, l, c) in enumerate(K): ax.bar(x + (j - 1.5) * w, T[k], w * 0.92, color=c, label=l)
ax.axhline(0, color='#333', lw=0.8); ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=12); ax.set_ylabel('Change in AUC over the nine terrain factors'); ax.grid(axis='y', color='#eee'); ax.set_axisbelow(True)
ax.legend(frameon=False, ncol=4, loc='upper left', fontsize=13); fig.tight_layout(); fig.savefig('outputs/characterization/Fig_components.png', dpi=200); print(T[['region', 'type', 'base']].round(3).to_string(index=False))
