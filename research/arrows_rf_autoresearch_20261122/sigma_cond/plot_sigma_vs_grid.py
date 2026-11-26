"""Compare, seed 0: Gaussian cell (grid v2), Student nu=5 cell (grid v2, lam-conditioned, corrected analytic part),
Student nu=5 with latent-scale conditioning (sigma_cond.py). Mean test readout per true d (2000 test images, ~500 per d) vs scale
(lam for the grid cells; sigma for the sigma-conditioned model, the 29 protocol values). Dotted = d, grey = holdout-selected scale.
  python -B plot_sigma_vs_grid.py -> sigma_vs_grid_n5.png, sigma_vs_grid_n5.json
"""
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
H = Path(__file__).resolve().parent; A = H.parent
RUNS = [('Gaussian (grid v2)', A/'grid_runs_v2/b2_ninf/seed0', 'λ'),
        ('Student ν=5, conditioned on λ (grid v2)', A/'grid_runs_v2/b2_n5/seed0', 'λ'),
        ('Student ν=5, conditioned on latent σ', H/'runs/b2_n5_sigma/seed0', 'σ')]
cols = plt.cm.viridis(np.linspace(0, 0.85, 4))
fig, axs = plt.subplots(2, 3, figsize=(16, 8), sharey=True)
tab = {}
for j, (name, run, xl) in enumerate(RUNS):
    z = np.load(run/'curves.npz'); r = json.loads((run/'result.json').read_text()); k = r['selected_index']
    tab[name] = dict(selected_scale=r['selected_lambda'], full_mae=r['test_full_mae'], resp_mae=r['test_response_mae'],
                     full_mean_per_d={6*q: float(z['test_full'][z['test_target'] == 6*q, k].mean()) for q in range(1, 5)},
                     resp_mean_per_d={6*q: float(z['test_response'][z['test_target'] == 6*q, k].mean()) for q in range(1, 5)},
                     best_resp_mae_over_scales=float(min(r['test_response_mae_curve'])))
    for i, (key, lab, mk) in enumerate([('test_full', 'Full', 'test_full_mae'), ('test_response', 'Response', 'test_response_mae')]):
        a = axs[i, j]
        for q in range(1, 5):
            a.plot(z['scales'], z[key][z['test_target'] == 6*q].mean(0), color=cols[q-1], lw=1.8, label=f'd = {6*q}')
            a.axhline(6*q, color=cols[q-1], ls=':', lw=1)
        a.axvline(r['selected_lambda'], color='0.5', lw=1)
        a.set_xscale('log'); a.set_yscale('symlog', linthresh=1); a.set_ylim(-2e3, 4e5); a.grid(alpha=0.25)
        a.set_title(f'{name}\n{lab}: MAE at selected {xl} = {r[mk]:.2f} ({xl}* = {r["selected_lambda"]:.3g})', fontsize=9)
        a.set_xlabel(xl); a.tick_params(labelleft=True)
axs[0, 0].legend(fontsize=8, loc='upper right'); axs[0, 0].set_ylabel('mean readout (symlog)'); axs[1, 0].set_ylabel('mean readout (symlog)')
fig.suptitle('Arrows, seed 0: mean LID readout per true d (dotted = d; grey = holdout-selected scale), 2000 test images', fontsize=11)
fig.tight_layout(); fig.savefig(H/'sigma_vs_grid_n5.png', dpi=110)
(H/'sigma_vs_grid_n5.json').write_text(json.dumps(tab, indent=1))
print(json.dumps(tab, indent=1))
