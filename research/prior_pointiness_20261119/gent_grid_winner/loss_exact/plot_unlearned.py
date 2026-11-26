"""Heatmaps of the UNLEARNED FRACTION of the held-out FM loss (loss_normalized_table.json; run analysis.py first).

U = E[model excess] / (L0 - L*): 0 = the model is the exact conditional expectation (Bayes floor), 1 = no better than the best
constant predictor.  All values are below 0.02, so the panels show 1000 U.  Layout as plot_loss_heatmap.py: one panel per task, rows beta = 2, 3, 4, 8 (+ the ball for the velocity
head), columns nu = 2.5, 3, 5, 10, 30, inf; colour and number = U of the trained model (EMA weights at step 70,000) on
256 held-out points x 16 draws (t, Z) of the model's own noise source, mean over the seeds available; small text = seed sd
(2 significant digits; n when fewer than 3 seeds).  Last panel: U / U of the Gaussian cell (beta 2, nu inf) of the same
task, geometric mean over the 7 tasks (a plain mean would be dominated by uniform and spaghetti).  Lower = lighter (viridis_r).
  ../heatmap_unlearned_velocity.png, ../heatmap_unlearned_score.png                       (all draws)
  ../heatmap_unlearned_<head>_bins_nominal.png   rows of panels = bins of lam = (1 - t)/t: < 0.1, 0.1 - 1, > 1
  ../heatmap_unlearned_<head>_bins_matched.png   bins of lam * s_d(beta, nu, d_task) (s_d: slice scale, BOARD 4k)
In the bin figures every task column shares one colour scale across its three bins; '—' = no model or < 50 draws in the bin.
"""
from collections import defaultdict
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
GRID = HERE.parent
T = json.loads((GRID/'loss_normalized_table.json').read_text())
rows = T['models']
TASKS = [('spiral', 'spiral (d=1)'), ('uniform', 'uniform (d=20)'), ('exp', 'exp (d=2)'), ('crescent', 'crescent (d=3)'),
         ('gaussian4', 'gaussian4 (d=5)'), ('spaghetti', 'spaghetti (d=1)'), ('sphere4', 'sphere4 (d=5)')]
NUS = ['2.5', '3', '5', '10', '30', 'inf']
BIN_NAMES = T['bins']['names']


def collect(head, key=None, b_idx=None):
    vals = defaultdict(dict)                                   # (task, beta, nu) -> {seed: U}
    for r in rows:
        if head not in r:
            continue
        h = r[head]
        v = h['U'] if key is None else h[key][b_idx]['U']
        if v is not None:
            vals[(r['task'], r['beta'], r['nu'])][r['seed']] = 1000*v          # shown in units of 10^-3
    return vals


def matrix(vals, task, betas):
    M = np.full((len(betas), len(NUS)), np.nan); S = {}
    for i, b in enumerate(betas):
        for k, n in enumerate(NUS):
            s = vals.get((task, b, n), {})
            if s:
                M[i, k] = np.mean(list(s.values())); S[(i, k)] = s
    return M, S


def panel(ax, fig, M, S, title, betas, vmin=None, vmax=None, fs=9, sub=True):
    im = ax.imshow(M, cmap='viridis_r', aspect='auto', vmin=vmin, vmax=vmax)
    lo = np.nanmin(M) if vmin is None else vmin; hi = np.nanmax(M) if vmax is None else vmax
    for i in range(len(betas)):
        for k in range(len(NUS)):
            if not np.isfinite(M[i, k]):
                ax.text(k, i, '—', ha='center', va='center', fontsize=fs, color='0.4'); continue
            c = 'white' if (M[i, k]-lo)/(hi-lo+1e-12) > 0.55 else 'black'
            s = S.get((i, k), {})
            ax.text(k, i-(0.12 if sub else 0), f'{M[i, k]:.2f}' if abs(M[i, k]) < 10 else f'{M[i, k]:.1f}', ha='center',
                    va='center', fontsize=fs, color=c)
            if sub and s:
                txt = f'±{np.std(list(s.values()), ddof=1):.2g}' if len(s) > 1 else ''
                if len(s) < 3:
                    txt += f'  n={len(s)}'
                ax.text(k, i+0.22, txt, ha='center', va='center', fontsize=fs-2.5, color=c)
    ax.set_xticks(range(len(NUS)), [f'ν={n}' if n != 'inf' else 'ν=∞' for n in NUS], fontsize=8)
    ax.set_yticks(range(len(betas)), [f'β={b}' if b != 'inf' else 'ball' for b in betas], fontsize=8)
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)


def task_mean(vals, betas):
    """U / U of the Gaussian cell (beta 2, nu inf) of the same task (seed means), geometric mean over the 7 tasks."""
    M = np.full((len(betas), len(NUS)), np.nan); S = {}
    for i, b in enumerate(betas):
        for k, n in enumerate(NUS):
            per = [np.log(np.mean(list(vals[(t, b, n)].values()))/np.mean(list(vals[(t, '2', 'inf')].values())))
                   for t, _ in TASKS if vals.get((t, b, n)) and vals.get((t, '2', 'inf'))]
            if len(per) == len(TASKS):
                M[i, k] = np.exp(np.mean(per))
    return M, S


def overall(head):
    betas = ['2', '3', '4', '8'] + (['inf'] if head == 'velocity' else [])
    vals = collect(head)
    fig, axes = plt.subplots(2, 4, figsize=(19, 8.6), layout='constrained')
    for ax, (task, name) in zip(axes.flat, TASKS):
        M, S = matrix(vals, task, betas)
        panel(ax, fig, M, S, name, betas)
    M, S = task_mean(vals, betas)
    panel(axes.flat[-1], fig, M, S, 'U / U(Gaussian cell), geometric mean over the 7 tasks', betas, sub=False)
    target = 'X − Z (velocity head; with the ball)' if head == 'velocity' else 'ψ(Z) (kernel-score head; no ball)'
    fig.suptitle(f'Unlearned fraction U = (L − L*)/(L0 − L*) of the held-out FM loss, in units of 10⁻³ (number 1.00 = 0.1%), target {target}\n'
                 'L* = Bayes floor (loss of the exact conditional expectation for the same source), L0 = best constant predictor; '
                 '0 = exact, 1 = no better than a constant.  256 held-out points × 16 draws (t, Z) per model; mean over seeds.',
                 fontsize=11)
    out = GRID/f'heatmap_unlearned_{head}.png'
    fig.savefig(out, dpi=110); plt.close(fig)
    print(out)


def binned(head, kind):
    betas = ['2', '3', '4', '8'] + (['inf'] if head == 'velocity' else [])
    key = f'bins_{kind}'
    allv = [collect(head, key, j) for j in range(len(BIN_NAMES))]
    fig, axes = plt.subplots(len(BIN_NAMES), 8, figsize=(34, 3.4*len(BIN_NAMES)+1.2), layout='constrained')
    for col, (task, name) in enumerate(TASKS+[('mean', 'U / U(Gaussian), geo. mean over tasks')]):
        Ms = []
        for j in range(len(BIN_NAMES)):
            Ms.append(matrix(allv[j], task, betas) if task != 'mean' else task_mean(allv[j], betas))
        fin = np.concatenate([m[0][np.isfinite(m[0])] for m in Ms]) if any(np.isfinite(m[0]).any() for m in Ms) else np.array([0, 1])
        vmin, vmax = float(fin.min()), float(fin.max())
        for j in range(len(BIN_NAMES)):
            lab = 'λ' if kind == 'nominal' else 'λ·s_d'
            panel(axes[j, col], fig, Ms[j][0], Ms[j][1], f'{name}\n{lab} {BIN_NAMES[j]}', betas, vmin, vmax, fs=7.5, sub=False)
    what = ('nominal noise scale λ = (1 − t)/t' if kind == 'nominal'
            else 'matched scale λ·s_d(β, ν, d_task), s_d² = c² M(d+1)/(d M(d−1)) (per-coordinate scale of the kernel slice; BOARD 4k)')
    fig.suptitle(f'Unlearned fraction (units of 10⁻³) of the held-out FM loss ({head} head) by bins of the {what}.\n'
                 'U_bin = E[excess · 1_bin] / E[(L0 − L*) · 1_bin]; each task column shares one colour scale; '
                 '— = < 50 of the 4096 draws in the bin or no model.', fontsize=12)
    out = GRID/f'heatmap_unlearned_{head}_bins_{kind}.png'
    fig.savefig(out, dpi=90); plt.close(fig)
    print(out)


if __name__ == '__main__':
    for head in ('velocity', 'score'):
        overall(head)
        for kind in ('nominal', 'matched'):
            binned(head, kind)
