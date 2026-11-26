"""Spiral Full LID curves split by where the test point lies on the spiral. Generator: t ~ U[1, 100], radius r = 1/t,
angle t^2, so the radial gap between neighbouring turns at radius r is Delta_raw = 1/t - 1/sqrt(t^2 + 2 pi) ~ pi r^3;
in protocol units Delta = Delta_raw / scale. Groups: tail (outer turns, r > 0.1, t < 10) and centre (r < 0.1).
Curves: mean over the group's test points of Full LID; winner-family models (EMA last step), 5 pilots (final weights),
exact generator-based reference (exact_reference.npz). Shaded: 10-90% range of Delta in the group.
Right panel: Full vs lambda / Delta over all 1000 test points (binned mean)."""
import json, sys
from pathlib import Path
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, '/home/coder/project/lid-repo')
from experiments.fair_campaign import inventory, dataset_spec
from datasets.registry import load_split
HERE = Path(__file__).resolve().parent
AR = Path('/home/coder/project/lid-repo/paper/notes/spiral_autoresearch_20261120/results')
DATA = Path('/home/coder/project/lid-repo/data/lid_benchmarks_exact/benchmarks')
_, cells = inventory(); cell = next(c for c in cells if c.key == 'e1/e1_spiral_pca/coefficients')
te = np.asarray(load_split(DATA, dataset_spec(cell), 'test', representation=cell.representation, mmap_mode='r').features, dtype=np.float64).reshape(-1, 30)
with np.load(HERE/'runs/rectified_flow/seed0/e1__e1_spiral_pca__coefficients/test_predictions.npz') as z: qid = z['query_ids']
y = te[qid]; r = np.hypot(y[:, 0], y[:, 1]); t = 1/r
scale = 0.018260465934872627
gap = (1/t - 1/np.sqrt(t*t + 2*np.pi))/scale
ref = np.load(HERE/'exact_reference.npz'); lam = ref['spiral__lam']; Fref = ref['spiral__Fref']
runs = [('f_b4096_s0', 'winner, seed 0 (LR 1e-3)'), ('f_b4096_s1', 'winner, seed 1 (LR 1e-3)'), ('f_b4096_s2', 'winner, seed 2 (LR 1e-3)'),
        ('f_b4096_lr3e-4_s0', 'same recipe, LR 3e-4'), ('f_b4096_fp32_s0', 'same recipe, FP32')]
P = {n: np.load(AR/f'lid_curves/{n}.npz')['prediction'] for n, _ in runs}
for n in P: assert np.allclose(np.load(AR/f'lid_curves/{n}.npz')['scales'], lam)
pil = [np.load(AR/f'lid_curves/pilot_s{s}_final.npz')['prediction'] for s in range(5)]
col = plt.cm.viridis(np.linspace(0, .85, len(runs)))
groups = [('tail: outer turns, r > 0.1', r > 0.1), ('centre: r < 0.1', r < 0.1)]
fig, ax = plt.subplots(1, 3, figsize=(19, 5.4))
for k, (title, g) in enumerate(groups):
    a = ax[k]
    for s in range(5):
        a.plot(lam, pil[s][g].mean(0), color='0.65', lw=1, label='5 pilots (final weights)' if s == 0 else None)
    for (n, lab), c in zip(runs, col):
        a.plot(lam, P[n][g].mean(0), color=c, lw=2, label=lab)
    a.plot(lam, Fref[g].mean(0), 'k--', lw=2.2, label='exact reference (generator)')
    lo, hi = np.percentile(gap[g], [10, 90]); a.axvspan(lo, hi, color='tab:orange', alpha=.15, label='distance between turns (10–90%)')
    a.axhline(1, color='k', ls='-.', lw=1); a.set_xscale('log'); a.set_ylim(0, 3.2); a.grid(alpha=.3)
    a.set_title(f'{title} — {g.sum()} points'); a.set_xlabel('λ'); a.set_ylabel('Full LID, group mean')
ax[0].legend(fontsize=7.5, loc='upper right')
x = (lam[None, :]/gap[:, None]).ravel(); bins = np.logspace(-3, 7, 31); mid = np.sqrt(bins[1:]*bins[:-1])
def binned(v):
    v = v.ravel(); idx = np.digitize(x, bins) - 1
    return np.array([v[idx == b].mean() if (idx == b).sum() >= 20 else np.nan for b in range(len(mid))])
ax[2].plot(mid, binned(np.mean(pil, 0)), color='0.5', lw=1.5, label='pilots, mean of 5')
ax[2].plot(mid, binned(P['f_b4096_lr3e-4_s0']), color=col[3], lw=2, label='winner recipe, LR 3e-4')
ax[2].plot(mid, binned(Fref), 'k--', lw=2.2, label='exact reference')
ax[2].axvline(1, color='tab:orange', lw=1.5); ax[2].axhline(1, color='k', ls='-.', lw=1)
ax[2].set_xscale('log'); ax[2].set_ylim(0, 3.2); ax[2].grid(alpha=.3); ax[2].legend(fontsize=8)
ax[2].set_xlabel('λ / (distance between turns at this point)'); ax[2].set_title('all 1000 points: Full vs λ divided by the turn spacing')
fig.tight_layout(); fig.savefig(HERE/'winner_lid_by_radius.png', dpi=110)
print('points: tail', int((r > 0.1).sum()), 'centre', int((r < 0.1).sum()))
print('gap (protocol units) percentiles 10/50/90: tail', np.round(np.percentile(gap[r > 0.1], [10, 50, 90]), 4), 'centre', np.round(np.percentile(gap[r < 0.1], [10, 50, 90]), 6))
print('share of test points whose turn gap exceeds the smallest grid lambda (0.0039):', float((gap > lam[0]).mean()))
for title, g in groups:
    print(title, '| ref:', np.round(Fref[g].mean(0)[[0, 4, 8, 12, 16]], 2), '| LR3e-4:', np.round(P['f_b4096_lr3e-4_s0'][g].mean(0)[[0, 4, 8, 12, 16]], 2),
          '| pilots:', np.round(np.mean(pil, 0)[g].mean(0)[[0, 4, 8, 12, 16]], 2), '| lam', np.round(lam[[0, 4, 8, 12, 16]], 3))
