"""Grid v2, beta = 2: mean test Response vs lam * s_d (s_d of the cell noise law, D = 3072, d = 6k), all nu on one axis per true d.
Checks whether the heavy-tail curves are the Gaussian curve shifted by 1/s_d. Mean over test images with LID d, then over seeds.
  python -B plot_collapse_b2_v2.py -> collapse_b2_v2.png
"""
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
H = Path(__file__).resolve().parent; G = H.parent/'grid_runs_v2'
NUS = ['2.5', '3', '5', '10', '30', 'inf']; cols = plt.cm.viridis(np.linspace(0, 0.9, 6))
fig, axs = plt.subplots(1, 4, figsize=(18, 4.3), sharey=True)
for j, n in enumerate(NUS):
    runs = sorted((G/f'b2_n{n}').glob('seed*/curves.npz')); Z = [np.load(r) for r in runs]
    sd = json.loads((runs[0].parent/'result.json').read_text())['s_d']
    for k in range(1, 5):
        m = np.mean([z['test_response'][z['test_target'] == 6*k].mean(0) for z in Z], 0)
        axs[k-1].plot(Z[0]['scales']*sd[str(k)], m, color=cols[j], lw=2.4 if n == 'inf' else 1.4, label=f'ν = {n} (s_d = {sd[str(k)]:.3g})')
for k in range(1, 5):
    a = axs[k-1]; a.axhline(6*k, color='k', ls=':', lw=1)
    a.set_xscale('log'); a.set_yscale('symlog', linthresh=1); a.set_ylim(-20, 1000); a.grid(alpha=0.25)
    a.set_xlabel('λ · s_d'); a.set_title(f'true d = {6*k}', fontsize=10)
axs[0].set_ylabel('mean Response (symlog)'); axs[0].legend(fontsize=7)
fig.suptitle('Arrows grid v2, β = 2: Response vs λ·s_d (dotted = d); a pure 1/s_d shift would put all ν on the Gaussian (thick) curve', fontsize=10)
fig.tight_layout(); fig.savefig(H/'collapse_b2_v2.png', dpi=110)
