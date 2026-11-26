"""Plain U-Net (no analytic part, lambda-conditioned, 97200 steps) vs earlier variants, seed 0, Arrows.
Rows: Full vs scale, Response vs scale. Mean test readout per true d (2000 test images). Grey: holdout-selected scale by the same readout.
Table: test MAE at the holdout-selected scale for Full and Response (selection by the same readout), mean readout per d.
  python -B plot_noanalytic.py -> noanalytic_vs_others.png, noanalytic_table.json
"""
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
H = Path(__file__).resolve().parent; A = H.parent
RUNS = [('Gauss, no analytic part', H/'runs/b2_ninf/seed0', 'λ'),
        ('ν=5, no analytic part', H/'runs/b2_n5/seed0', 'λ'),
        ('Gauss, Gaussian analytic part (v2)', A/'grid_runs_v2/b2_ninf/seed0', 'λ'),
        ('ν=5, corrected analytic part (v2)', A/'grid_runs_v2/b2_n5/seed0', 'λ'),
        ('ν=3, Gaussian analytic part (v1)', A/'grid_runs/b2_n3/seed0', 'λ'),
        ('ν=5, σ-conditioned, Gaussian part', A/'sigma_cond/runs/b2_n5_sigma/seed0', 'σ')]
cols = plt.cm.viridis(np.linspace(0, 0.85, 4))
fig, axs = plt.subplots(2, 6, figsize=(25, 8), sharey=True)
tab = {}
for j, (name, run, xl) in enumerate(RUNS):
    z = np.load(run/'curves.npz'); lam = z['scales']; row = {}
    for key in ['full', 'response']:
        mh = np.abs(z['holdout_'+key]-z['holdout_target'][:, None]).mean(0); k = int(np.argmin(mh))
        row[key] = dict(scale_star=float(lam[k]), test_mae=float(np.abs(z['test_'+key][:, k]-z['test_target']).mean()),
                        mean_per_d=[round(float(z['test_'+key][z['test_target'] == 6*q, k].mean()), 1) for q in range(1, 5)])
    tab[name] = row
    for i, key in enumerate(['full', 'response']):
        a = axs[i, j]
        for q in range(1, 5):
            a.plot(lam, z['test_'+key][z['test_target'] == 6*q].mean(0), color=cols[q-1], lw=1.8, label=f'd = {6*q}')
            a.axhline(6*q, color=cols[q-1], ls=':', lw=1)
        a.axvline(row[key]['scale_star'], color='0.5', lw=1)
        a.set_xscale('log'); a.set_yscale('symlog', linthresh=1); a.set_ylim(-2e3, 4e5); a.grid(alpha=0.25); a.tick_params(labelleft=True)
        a.set_xlabel(xl)
        a.set_title(f"{name}\n{'Full' if key == 'full' else 'Response'}: MAE {row[key]['test_mae']:.2f} at {xl}* = {row[key]['scale_star']:.3g}", fontsize=9)
axs[0, 0].legend(fontsize=8); axs[0, 0].set_ylabel('mean readout (symlog)'); axs[1, 0].set_ylabel('mean readout (symlog)')
fig.suptitle('Arrows, seed 0: mean readout per true d (dotted = d); grey = holdout-selected scale (selection by the same readout); 2000 test images', fontsize=11)
fig.tight_layout(); fig.savefig(H/'noanalytic_vs_others.png', dpi=100)
(H/'noanalytic_table.json').write_text(json.dumps(tab, indent=1))
for n, r in tab.items():
    print(f"{n:36s} Full: {r['full']['scale_star']:7.3g} MAE {r['full']['test_mae']:.2f} {r['full']['mean_per_d']} | Resp: {r['response']['scale_star']:7.3g} MAE {r['response']['test_mae']:.2f} {r['response']['mean_per_d']}")
