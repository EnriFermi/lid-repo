"""Rectified-flow training curves of every seed, one column per task.

Top: train_loss (FM loss averaged over the 500 steps before each validation). Bottom: holdout FM loss of the raw
weights (solid) and of the EMA weights (dashed, logged only in the terminal phase); dot = checkpoint selected for the
cell (lowest holdout loss; best_step and validation_candidate in history.jsonl). Vertical dotted line = start of the
terminal LR decay (step 120000). y-axis zoomed to steps >= 5000.

  /home/coder/project/lid-repo/.venv/bin/python plot_training_curves.py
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
colors = plt.cm.viridis(np.linspace(0, 0.85, 5))
fig, axes = plt.subplots(2, 7, figsize=(30, 8.5), constrained_layout=True)
for k, (cell, name) in enumerate(CELLS):
    top, bot = axes[0, k], axes[1, k]
    lo_t, hi_t, lo_v, hi_v = [], [], [], []
    for s, col in enumerate(colors):
        run = RUNS/f'seed{s}'/cell
        h = [json.loads(l) for l in (run/'history.jsonl').read_text().splitlines()]
        c = json.loads((run/'complete.json').read_text())
        st = np.array([r['step'] for r in h]); tr = np.array([r['train_loss'] for r in h])
        raw = np.array([r['raw_validation_loss'] for r in h], float)
        ema = np.array([np.nan if r['ema_validation_loss'] is None else r['ema_validation_loss'] for r in h])
        top.plot(st, tr, color=col, lw=1.3, label=f"seed {s}: best step {c['best_step']}")
        bot.plot(st, raw, color=col, lw=1.3); bot.plot(st, ema, color=col, lw=1.3, ls='--')
        b = c['best_step']; rb = next(r for r in h if r['step'] == b)
        yb = rb['ema_validation_loss'] if rb['validation_candidate'] == 'ema' else rb['raw_validation_loss']
        bot.plot(b, yb, 'o', ms=8, color=col, mec='white', mew=1.4, zorder=4)
        late = st >= 5000
        lo_t.append(tr[late].min()); hi_t.append(np.percentile(tr[late], 98))
        lo_v.append(np.nanmin(raw[late])); hi_v.append(np.percentile(raw[late], 98))
    for ax, lo, hi in ((top, lo_t, hi_t), (bot, lo_v, hi_v)):
        pad = .05*(max(hi)-min(lo)); ax.set_ylim(min(lo)-pad, max(hi)+pad)
        ax.axvline(120000, color='0.5', ls=':', lw=1.1); ax.grid(alpha=.25, lw=.6)
        ax.spines[['top', 'right']].set_visible(False)
        ax.ticklabel_format(axis='x', style='sci', scilimits=(3, 3))
    top.set_title(name, fontsize=12); top.legend(fontsize=8, frameon=False)
    bot.set_xlabel('step')
    if k == 0:
        top.set_ylabel('FM loss, training'); bot.set_ylabel('FM loss, holdout')
fig.savefig(HERE/'seed_training_curves.png', dpi=110)
print(HERE/'seed_training_curves.png')
