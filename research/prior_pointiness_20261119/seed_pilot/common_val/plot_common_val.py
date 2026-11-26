"""Holdout FM loss during training of the 5 canonical spiral seeds, all measured on the SAME triples.
Left: 64 triples per holdout point (set K64). Middle: one triple per point (set V0, protocol-sized), same for all seeds.
Right: seed 0 on the five different one-triple-per-point sets V0..V4. Raw weights every 500 steps; EMA after 120k (dashed)."""
import json
from pathlib import Path
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
C = {s: json.load(open(HERE/f'runs/canon_s{s}/val_curve.json')) for s in range(5)}
col = plt.cm.viridis(np.linspace(0, .85, 5))
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6), sharey=True)
for s in range(5):
    st = np.array([r['step'] for r in C[s]])
    ax[0].plot(st/1e3, [r['raw']['K64'] for r in C[s]], color=col[s], lw=1.2, label=f'seed {s}')
    ax[1].plot(st/1e3, [r['raw']['V'][0] for r in C[s]], color=col[s], lw=1.2, label=f'seed {s}')
    ax[2].plot(st/1e3, [r['raw']['V'][s] for r in C[0]], color=col[s], lw=1.2, label=f'set V{s}')
    e = [(r['step'], r['ema']['K64'], r['ema']['V'][0]) for r in C[s] if 'ema' in r]
    if e:
        e = np.array(e); ax[0].plot(e[:, 0]/1e3, e[:, 1], color=col[s], ls='--', lw=1); ax[1].plot(e[:, 0]/1e3, e[:, 2], color=col[s], ls='--', lw=1)
ax[0].set_title('5 seeds, the same 64 triples per point'); ax[1].set_title('5 seeds, the same single triple per point (V0)')
ax[2].set_title('seed 0 on five different sets of 1 triple per point')
for a in ax: a.set_xlabel('training step, thousands'); a.grid(alpha=.3); a.legend(fontsize=8); a.set_ylim(0.15, 0.40)
ax[0].set_ylabel('FM loss, holdout (spiral)')
fig.tight_layout(); fig.savefig(HERE/'common_val_curves.png', dpi=110)
for s in range(5):
    k = np.array([r['raw']['K64'] for r in C[s]]); v = np.array([r['raw']['V'][0] for r in C[s]])
    print(f"seed {s}: K64 final {k[-1]:.4f}, min {k.min():.4f}; V0 final {v[-1]:.4f}, min {v.min():.4f} at step {C[s][int(v.argmin())]['step']}; "
          f"V0 largest jump between neighbouring evals {np.abs(np.diff(v[20:])).max():.4f}, K64 largest jump {np.abs(np.diff(k[20:])).max():.4f}")
