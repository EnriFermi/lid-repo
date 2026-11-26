"""LID curves of the two plain U-Nets without analytic part (seed 0): Gaussian and Student nu=5.
Columns: Gauss full range (symlog y), nu=5 full range, Gauss zoom (linear y, lambda 1..300), nu=5 zoom.
Rows: Full, Response. Lines: mean test readout per true d (2000 test images); band: 25-75% quantiles; dotted: true d;
grey vertical: holdout-selected lambda (selection by the same readout).
  python -B plot_noanalytic_curves.py -> noanalytic_curves.png
"""
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
H = Path(__file__).resolve().parent
RUNS = [('Gauss, no analytic part', H/'runs/b2_ninf/seed0'), ('Student ν=5, no analytic part', H/'runs/b2_n5/seed0')]
cols = plt.cm.viridis(np.linspace(0, 0.85, 4))
fig, axs = plt.subplots(2, 4, figsize=(20, 9))
for j, (name, run) in enumerate(RUNS):
    z = np.load(run/'curves.npz'); lam = z['scales']; yt = z['test_target']
    for i, key in enumerate(['full', 'response']):
        mh = np.abs(z['holdout_'+key]-z['holdout_target'][:, None]).mean(0); k = int(np.argmin(mh))
        mae = np.abs(z['test_'+key][:, k]-yt).mean()
        for zoom in (0, 1):
            a = axs[i, j+2*zoom]
            for q in range(1, 5):
                c = z['test_'+key][yt == 6*q]
                a.plot(lam, c.mean(0), color=cols[q-1], lw=1.8, label=f'd = {6*q}')
                if zoom:
                    a.fill_between(lam, np.quantile(c, .25, 0), np.quantile(c, .75, 0), color=cols[q-1], alpha=0.15, lw=0)
                a.axhline(6*q, color=cols[q-1], ls=':', lw=1)
            a.axvline(lam[k], color='0.5', lw=1)
            a.set_xscale('log'); a.grid(alpha=0.25); a.set_xlabel('λ')
            if zoom:
                a.set_xlim(1, 300); a.set_ylim(-5, 45)
            else:
                a.set_yscale('symlog', linthresh=1); a.set_ylim(-2e2, 2e3)
            a.set_title(f"{name}{' (zoom, band 25-75%)' if zoom else ''}\n{'Full' if key == 'full' else 'Response'}: "
                        f"MAE {mae:.2f} at λ* = {lam[k]:.3g}", fontsize=10)
axs[0, 0].legend(fontsize=9); axs[0, 0].set_ylabel('Full: mean readout'); axs[1, 0].set_ylabel('Response: mean readout')
fig.suptitle('Arrows, plain two-head U-Net without analytic part, λ-conditioned, 97200 steps, seed 0. '
             'Dotted = true d; grey = holdout-selected λ (same readout); 2000 test images', fontsize=11)
fig.tight_layout(); fig.savefig(H/'noanalytic_curves.png', dpi=100)
