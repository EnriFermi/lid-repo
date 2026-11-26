"""LID curves of grid v2 (corrected per-noise analytic part), beta = 2, all nu.
Per panel: mean over test images with true LID d = 6k (2000 test images, ~500 per d) of the readout T(x, lam), then mean over seeds.
Top row Full, bottom row Response. Dotted horizontals: d. Vertical grey line: holdout-selected lambda* (median over seeds).
  python -B plot_curves_b2_v2.py -> curves_b2_v2.png
"""
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
H = Path(__file__).resolve().parent; G = H.parent/'grid_runs_v2'
NUS = ['2.5', '3', '5', '10', '30', 'inf']
cols = plt.cm.viridis(np.linspace(0, 0.85, 4))
fig, axs = plt.subplots(2, 6, figsize=(21, 7), sharex=True, sharey=True)
for j, n in enumerate(NUS):
    runs = sorted((G/f'b2_n{n}').glob('seed*/curves.npz'))
    Z = [np.load(r) for r in runs]; res = [json.loads((r.parent/'result.json').read_text()) for r in runs]
    lam = Z[0]['scales']; ls = float(np.median([r['selected_lambda'] for r in res]))
    for i, (key, name, mk) in enumerate([('test_full', 'Full', 'test_full_mae'), ('test_response', 'Response', 'test_response_mae')]):
        a = axs[i, j]
        for k in range(1, 5):
            m = np.mean([z[key][z['test_target'] == 6*k].mean(0) for z in Z], 0)
            a.plot(lam, m, color=cols[k-1], lw=1.8, label=f'd = {6*k}')
            a.axhline(6*k, color=cols[k-1], ls=':', lw=1)
        a.axvline(ls, color='0.5', lw=1)
        a.set_xscale('log'); a.set_yscale('symlog', linthresh=1); a.set_ylim(-2e3, 4e5); a.grid(alpha=0.25)
        mae = np.mean([r[mk] for r in res])
        a.set_title(f'ν = {n}: {name}\nMAE at λ* = {mae:.2f}, λ* = {ls:.3g}, seeds {len(Z)}', fontsize=9)
        if i == 1: a.set_xlabel('λ')
    axs[0, j].tick_params(labelleft=True); axs[1, j].tick_params(labelleft=True)
axs[0, 0].set_ylabel('mean readout (symlog)'); axs[1, 0].set_ylabel('mean readout (symlog)'); axs[0, 0].legend(fontsize=8, loc='lower left')
fig.suptitle('Arrows grid v2, β = 2: mean LID readout vs λ per true d (dotted = d; grey = holdout-selected λ*), 2000 test images, mean over seeds', fontsize=11)
fig.tight_layout(); fig.savefig(H/'curves_b2_v2.png', dpi=110)
