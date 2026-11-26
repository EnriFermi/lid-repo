"""Plot of exact_reference: top = mean over the 1000 test points of Full LID, exact reference (dashed) vs 5 seeds;
bottom = MAE over the test points, mean |model Jacobian trace - exact reference trace|, per seed, every lambda."""
from pathlib import Path
import json
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
z = np.load(HERE/'exact_reference.npz'); meta = json.loads((HERE/'exact_reference.json').read_text())
names = list(meta); cols = plt.cm.viridis(np.linspace(0, 0.85, 5))
fig, ax = plt.subplots(2, len(names), figsize=(3.3*len(names), 6.4), sharex=True)
for k, n in enumerate(names):
    lam, Fref, Rref, F, R = (z[f'{n}__{q}'] for q in ('lam', 'Fref', 'Tref', 'F', 'T'))
    ok = np.ones_like(Fref, bool); keep = np.ones(len(lam), bool)
    m = lambda A: np.array([A[ok[:, j], j].mean() if keep[j] else np.nan for j in range(len(lam))])
    a = ax[0, k]
    for s in range(5):
        a.plot(lam, m(F[s]), color=cols[s], lw=1.4, label=f'seed {s}')
    a.plot(lam, m(Fref), 'k--', lw=2, label='exact reference (generator)')
    a.axhline(meta[n]['d'], color='gray', ls='-.', lw=1); a.set_title(f"{n} (d = {meta[n]['d']:.0f})")
    a.set_xscale('log'); a.grid(alpha=.3)
    b = ax[1, k]
    for s in range(5):
        e = np.array([np.abs(R[s][:, j] - Rref[:, j])[ok[:, j]].mean() if keep[j] else np.nan for j in range(len(lam))])
        b.plot(lam, e, color=cols[s], lw=1.4, marker='o', ms=3)
    b.set_xscale('log'); b.set_yscale('log'); b.set_ylim(1e-3, 20); b.grid(alpha=.3); b.set_xlabel('λ')
ax[0, 0].set_ylabel('Full LID, mean over test points'); ax[1, 0].set_ylabel('MAE of Jacobian trace\n|model − reference|')
ax[0, 0].legend(fontsize=7, loc='lower left')
fig.suptitle('Exact posterior under the benchmark generator law; 1000 test points; all grid λ', fontsize=10)
fig.tight_layout(); fig.savefig(HERE/'exact_trace_error.png', dpi=110)
