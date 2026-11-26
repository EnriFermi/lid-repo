"""Spiral Full LID curves (mean over the 1000 test points) of the autoresearch winner recipe (EMA weights at the last
step, no checkpoint selection) vs the 5 canonical pilots (final weights) and the data-based reference posterior
(101 000 stored non-test points, shown only where >= 200 test points have ESS >= 100). Dots: lambda chosen by the
protocol rule (argmin of holdout MAE over the 29-point grid) for each winner-family model."""
import json
from pathlib import Path
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
AR = Path('/home/coder/project/lid-repo/paper/notes/spiral_autoresearch_20261120/results')
sel = json.load(open(AR/'lid_selection.json'))
runs = [('f_b4096_s0', 'winner, seed 0 (LR 1e-3)'), ('f_b4096_s1', 'winner, seed 1 (LR 1e-3)'), ('f_b4096_s2', 'winner, seed 2 (LR 1e-3)'),
        ('f_b4096_lr3e-4_s0', 'same recipe, LR 3e-4'), ('f_b4096_fp32_s0', 'same recipe, FP32')]
col = plt.cm.viridis(np.linspace(0, .85, len(runs)))
ref = np.load(HERE/'trace_error_vs_reference.npz')
lam_r, Fr, ess = ref['spiral__lam'], ref['spiral__Fref'], ref['spiral__ess']
ok = ess >= 100; keep = ok.sum(0) >= 200
fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
for k, ax in enumerate(axes):
    for s in range(5):
        z = np.load(AR/f'lid_curves/pilot_s{s}_final.npz')
        ax.plot(z['scales'], z['prediction'].mean(0), color='0.65', lw=1, label='5 canonical pilots (final weights)' if s == 0 else None)
    for (name, lab), c in zip(runs, col):
        z = np.load(AR/f'lid_curves/{name}.npz'); lam, m = z['scales'], z['prediction'].mean(0)
        ax.plot(lam, m, color=c, lw=2, label=lab)
        j = int(np.argmin(abs(lam - sel[name]['selected_lambda'])))
        ax.plot(lam[j], m[j], 'o', color=c, ms=8, mec='white', mew=1.2)
    ax.plot(lam_r[keep], np.array([Fr[ok[:, j], j].mean() for j in np.flatnonzero(keep)]), 'k--', lw=2,
            label='reference: posterior over 101k data points')
    ax.axhline(1, color='k', ls='-.', lw=1); ax.set_xscale('log'); ax.grid(alpha=.3); ax.set_xlabel('λ')
    ax.set_ylabel('Full LID, mean over 1000 test points')
    if k == 1: ax.set_xlim(0.3, 30)
    ax.set_ylim(0, 3.2)
axes[0].legend(fontsize=8, loc='upper right'); axes[0].set_title('spiral, d = 1; dot = λ selected by the protocol on holdout')
axes[1].set_title('same, λ from 0.3 to 30')
fig.tight_layout(); fig.savefig(HERE/'winner_lid_curves.png', dpi=110)
for name, lab in runs:
    z = np.load(AR/f'lid_curves/{name}.npz'); lam, m = z['scales'], z['prediction'].mean(0)
    print(f"{lab:32s} sel lam {sel[name]['selected_lambda']:.3g}  test MAE {sel[name]['test_mae']:.3f} | curve at lam 0.01/0.1/0.5/1.2/2/4.8/7.5/11.7/18: " +
          ' '.join(f'{m[int(np.argmin(abs(lam - v)))]:.2f}' for v in (0.01, 0.1, 0.5, 1.2, 2, 4.8, 7.5, 11.7, 18.3)))
