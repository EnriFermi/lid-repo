"""Per task: top = test-mean Full curve of every seed near the true LID, with the per-seed holdout-selected lambda (dot),
the shared lambda (argmin of the seed-mean holdout MAE, solid vertical) and the lambda <= 1 cap (dotted);
bottom = holdout MAE(lambda) of every seed (the quantity the selection minimises; mean over 1000 holdout points).

  /home/coder/project/lid-repo/.venv/bin/python plot_selection_zoom.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE/'runs/rectified_flow'
CELLS = [('e1__e1_spiral_pca__coefficients', 'spiral'), ('e2__e2_uniform_pca__coefficients', 'uniform'),
         ('e6__e6_exp_pca__coefficients', 'exp'), ('e7__e7_crescent_moon_radius3.0__coefficients', 'crescent'),
         ('e8__e8_gaussian4_pca__coefficients', 'gaussian4'), ('e8__e8_spaghetti_pca__coefficients', 'spaghetti'),
         ('e8__e8_sphere4_pca__coefficients', 'sphere4')]

fig, axes = plt.subplots(2, 7, figsize=(30, 8.5), constrained_layout=True, gridspec_kw=dict(height_ratios=[1.4, 1]))
colors = plt.cm.viridis(np.linspace(0, 0.85, 5))
for k, (cell, name) in enumerate(CELLS):
    top, bot = axes[0, k], axes[1, k]
    hs = []
    for s, col in enumerate(colors):
        run = RUNS/f'seed{s}'/cell
        c = json.loads((run/'complete.json').read_text())
        with np.load(run/'holdout_curve.npz') as z:
            lam, hmae = z['scales'], np.abs(z['prediction']-z['target'][:, None]).mean(0)
        with np.load(run/'test_scale_curves.npz') as z:
            m = z['common_prediction'].mean(0)
        with np.load(run/'test_predictions.npz') as z:
            d = float(np.unique(z['target'])[0])
        i = c['selection']['selected_index']
        top.plot(lam, m, color=col, lw=2.2 if s == 0 else 1.5, label=f'seed {s}: idx {i}, MAE {c["metrics"]["full"]["mae"]:.3f}')
        top.plot(lam[i], m[i], 'o', ms=8, color=col, mec='white', mew=1.5, zorder=4)
        bot.plot(lam, hmae, color=col, lw=1.5); bot.plot(lam[i], hmae[i], 'o', ms=7, color=col, mec='white', mew=1.2)
        hs.append(hmae)
    j = int(np.argmin(np.mean(hs, 0)))
    for ax in (top, bot):
        ax.axvline(lam[j], color='0.2', lw=1.2); ax.axvline(1.0, color='0.5', ls=':', lw=1.2)
        ax.set_xscale('log'); ax.set_xlim(3e-3, 30); ax.grid(alpha=.25, lw=.6)
        ax.spines[['top', 'right']].set_visible(False)
    top.axhline(d, color='0.35', ls='--', lw=1.1)
    top.set_ylim(max(0, d-max(1.0, .5*d)), d+max(1.0, .5*d) if d > 1 else 3)
    top.set_title(f'{name} (d = {d:g}); common λ = {lam[j]:.3g}', fontsize=11)
    top.legend(fontsize=7.5, frameon=False, loc='best')
    bot.set_yscale('log'); bot.set_xlabel('λ')
    if k == 0:
        top.set_ylabel('Full, mean over 1000 test points'); bot.set_ylabel('holdout MAE')
fig.savefig(HERE/'seed_selection_zoom.png', dpi=110)
print(HERE/'seed_selection_zoom.png')
