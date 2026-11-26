"""Heatmaps of the held-out LOSS of the winner beta x nu grid from loss_table.json (run heldout_loss.py first).

Same layout as plot_heatmap.py: one panel per task, rows beta = 2, 3, 4, 8 (+ the ball for the velocity head),
columns nu = 2.5, 3, 5, 10, 30, inf; colour and number = held-out loss of the trained model (EMA weights at step
70,000; 1000 held-out source-train points x 64 corruption draws from the model's OWN noise source, mean over the 30
coordinates), mean over the seeds available; small text = seed sd, 2 significant digits (and n when fewer than 3
seeds). Last panel:
loss / loss of the Gaussian cell (beta 2, nu inf) of the same task and seed set, geometric mean over the 7 tasks
(spiral included). Lower = lighter (viridis_r).
heatmap_loss_velocity.png: velocity head, target X - Z (with the ball).
heatmap_loss_score.png: kernel-score head, target kernel_score(Z) (no ball: it has no score head).
CAUTION: each noise source has its own irreducible loss (the loss of the exact conditional expectation), so a lower
loss in another source is not by itself a better model; within one cell (across seeds) the values are comparable.
"""
from collections import defaultdict
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
rows = json.loads((HERE/'loss_table.json').read_text())
TASKS = [('e1_spiral_pca', 'spiral (d=1)'), ('e2_uniform_pca', 'uniform (d=20)'), ('e6_exp_pca', 'exp (d=2)'),
         ('e7_crescent_moon_radius3.0', 'crescent (d=3)'), ('e8_gaussian4_pca', 'gaussian4 (d=5)'),
         ('e8_spaghetti_pca', 'spaghetti (d=1)'), ('e8_sphere4_pca', 'sphere4 (d=5)')]
NUS = ['2.5', '3', '5', '10', '30', 'inf']
CAVEAT = ('Caution: every noise source has its own irreducible loss (Bayes floor: loss of the exact conditional mean), so a lower '
          'value in another source is not by itself a better model;\nonly values within one cell (across seeds) are '
          'directly comparable.')


def fmt(v):
    return f'{v:.3f}' if abs(v) < 10 else f'{v:.1f}'


def cell_text(ax, k, i, value, sub, colour):
    ax.text(k, i-0.12, value, ha='center', va='center', fontsize=9, color=colour)
    ax.text(k, i+0.22, sub, ha='center', va='center', fontsize=6.5, color=colour)


def draw(metric, betas, out, head):
    vals = defaultdict(dict)                                   # (task, beta, nu) -> {seed: loss}
    for r in rows:
        if r[metric] is not None:
            vals[(r['task'], r['beta'], r['nu'])][r['seed']] = r[metric]
    fig, axes = plt.subplots(2, 4, figsize=(19, 8.6), layout='constrained')
    ratio = defaultdict(list)                                  # (beta, nu) -> [log ratio per task]
    for ax, (task, name) in zip(axes.flat, TASKS):
        M = np.full((len(betas), len(NUS)), np.nan)
        ref = vals.get((task, '2', 'inf'), {})
        for i, b in enumerate(betas):
            for k, n in enumerate(NUS):
                s = vals.get((task, b, n), {})
                if s:
                    M[i, k] = np.mean(list(s.values()))
                    common = [x for x in s if x in ref]
                    if common:
                        ratio[(b, n)].append(np.log(np.mean([s[x] for x in common])/np.mean([ref[x] for x in common])))
        im = ax.imshow(M, cmap='viridis_r', aspect='auto')
        lo, hi = np.nanmin(M), np.nanmax(M)
        for i, b in enumerate(betas):
            for k, n in enumerate(NUS):
                s = vals.get((task, b, n), {})
                if not s:
                    ax.text(k, i, '—', ha='center', va='center', fontsize=9, color='0.4'); continue
                c = 'white' if (M[i, k]-lo)/(hi-lo+1e-12) > 0.55 else 'black'
                sub = f'±{np.std(list(s.values()), ddof=1):.2g}' if len(s) > 1 else ''
                if len(s) < 3:
                    sub += f'  n={len(s)}'
                cell_text(ax, k, i, fmt(M[i, k]), sub, c)
        ax.set_title(name, fontsize=11)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    ax = axes.flat[-1]
    R = np.full((len(betas), len(NUS)), np.nan)
    for i, b in enumerate(betas):
        for k, n in enumerate(NUS):
            if ratio[(b, n)]:
                R[i, k] = np.exp(np.mean(ratio[(b, n)]))
    im = ax.imshow(R, cmap='viridis_r', aspect='auto')
    lo, hi = np.nanmin(R), np.nanmax(R)
    for i, b in enumerate(betas):
        for k, n in enumerate(NUS):
            if np.isnan(R[i, k]):
                ax.text(k, i, '—', ha='center', va='center', fontsize=9, color='0.4'); continue
            c = 'white' if (R[i, k]-lo)/(hi-lo+1e-12) > 0.55 else 'black'
            cell_text(ax, k, i, f'{R[i, k]:.2f}', f'{len(ratio[(b, n)])}/7 tasks' if len(ratio[(b, n)]) < 7 else '', c)
    ax.set_title('loss / loss(Gaussian), geom. mean over 7 tasks', fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    for ax in axes.flat:
        ax.set_xticks(range(len(NUS)), [f'ν={n}' if n != 'inf' else 'ν=∞' for n in NUS], fontsize=8)
        ax.set_yticks(range(len(betas)), [f'β={b}' if b != 'inf' else 'ball' for b in betas], fontsize=8)
    n_models = sum(len(v) for v in vals.values())
    fig.suptitle(f'{head}: held-out loss of the trained model (EMA weights, step 70k; 1000 held-out points × 64 draws '
                 f'of the model\'s own noise; mean over coordinates), mean over seeds ± seed sd\n({n_models} models, '
                 f'winner recipe). Lower = lighter. {CAVEAT}', fontsize=10.5)
    fig.savefig(out, dpi=130)
    print(out)


draw('velocity', ['2', '3', '4', '8', 'inf'], HERE/'heatmap_loss_velocity.png', 'Velocity head (target X − Z)')
draw('score', ['2', '3', '4', '8'], HERE/'heatmap_loss_score.png', 'Kernel-score head (target ψ(Z) = −∇log p_Z(Z))')
