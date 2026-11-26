"""Heatmaps of the winner beta x nu grid from results_table.json (run collect_results.py first).

heatmap_full_mae.png: one panel per task, rows beta = 2, 3, 4, 8, columns nu = 2.5, 3, 5, 10, 30, inf; colour and number =
Full test MAE (1000 test points, lambda selected on the held-out source-train split), mean over the seeds available;
small text = seed sd and seed count when fewer than 3. Last panel: MAE / MAE of the Gaussian cell (beta 2, nu inf) of
the same task and seed set, geometric mean over tasks (k/7 shown when tasks are missing). Lower = lighter.
heatmap_response_mae.png: the same for Response, plus the ball (beta = inf), which has Response only.
--table results_table_lam1.json --suffix _lam1: the same with lambda re-selected among lambda <= 1
(restricted_selection.py); output heatmap_*_mae_lam1.png.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); ap.add_argument('--table', default='results_table.json'); ap.add_argument('--suffix', default='')
ap.add_argument('--note', default='λ selected among all 29 scales 0.0039-999')
ARGS = ap.parse_args()
rows = json.loads((HERE/ARGS.table).read_text())
TASKS = [('e1_spiral_pca', 'spiral (d=1)'), ('e2_uniform_pca', 'uniform (d=20)'), ('e6_exp_pca', 'exp (d=2)'),
         ('e7_crescent_moon_radius3.0', 'crescent (d=3)'), ('e8_gaussian4_pca', 'gaussian4 (d=5)'),
         ('e8_spaghetti_pca', 'spaghetti (d=1)'), ('e8_sphere4_pca', 'sphere4 (d=5)')]
NUS = ['2.5', '3', '5', '10', '30', 'inf']   # 2.5 added 2026-11-21 (plan_nu2p5.json)


def draw(metric, betas, out, title):
    vals = defaultdict(dict)                                   # (task, beta, nu) -> {seed: mae}
    for r in rows:
        if r[metric] is not None:
            vals[(r['task'], r['beta'], r['nu'])][r['seed']] = r[metric]
    fig, axes = plt.subplots(2, 4, figsize=(19, 8.2))
    ratio = defaultdict(list)                                  # (beta, nu) -> [log ratio per task]
    for ax, (task, name) in zip(axes.flat, TASKS):
        M = np.full((len(betas), len(NUS)), np.nan)
        for i, b in enumerate(betas):
            for k, n in enumerate(NUS):
                s = vals.get((task, b, n), {})
                if s:
                    M[i, k] = np.mean(list(s.values()))
                    ref = vals.get((task, '2', 'inf'), {})
                    common = [x for x in s if x in ref]
                    if common:
                        ratio[(b, n)].append(np.log(np.mean([s[x] for x in common])/np.mean([ref[x] for x in common])))
        im = ax.imshow(M, cmap='viridis_r', aspect='auto')
        lo, hi = np.nanmin(M), np.nanmax(M)
        for i, b in enumerate(betas):
            for k, n in enumerate(NUS):
                s = vals.get((task, b, n), {})
                if not s:
                    ax.text(k, i, '—', ha='center', va='center', fontsize=9, color='0.4')
                    continue
                dark = (M[i, k]-lo)/(hi-lo+1e-12) > 0.55
                c = 'white' if dark else 'black'
                ax.text(k, i-0.12, f'{M[i, k]:.3f}', ha='center', va='center', fontsize=9, color=c)
                sub = f'±{np.std(list(s.values()), ddof=1):.3f}' if len(s) > 1 else ''
                if len(s) < 3:
                    sub += f'  n={len(s)}'
                ax.text(k, i+0.22, sub, ha='center', va='center', fontsize=6.5, color=c)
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
            ax.text(k, i-0.12, f'{R[i, k]:.2f}', ha='center', va='center', fontsize=9, color=c)
            if len(ratio[(b, n)]) < 7:
                ax.text(k, i+0.22, f'{len(ratio[(b, n)])}/7 tasks', ha='center', va='center', fontsize=6.5, color=c)
    ax.set_title('MAE / MAE(Gaussian), geom. mean over tasks', fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    for ax in axes.flat:
        ax.set_xticks(range(len(NUS)), [f'ν={n}' if n != 'inf' else 'ν=∞' for n in NUS], fontsize=8)
        ax.set_yticks(range(len(betas)), [f'β={b}' if b != 'inf' else 'ball' for b in betas], fontsize=8)
    n_cells = sum(len(v) for v in vals.values())
    fig.suptitle(f'{title}: test MAE at the held-out-selected λ ({ARGS.note}), mean over seeds\n({n_cells} trained models; '
                 'winner recipe, 70k steps). Lower = lighter.', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=130)
    print(out)


draw('full_mae', ['2', '3', '4', '8'], HERE/f'heatmap_full_mae{ARGS.suffix}.png', 'Full')
draw('response_mae', ['2', '3', '4', '8', 'inf'], HERE/f'heatmap_response_mae{ARGS.suffix}.png', 'Response')
