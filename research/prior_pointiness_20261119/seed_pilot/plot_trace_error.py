"""Plot of trace_error_vs_reference: top = mean Full LID over the test points whose reference is valid (ESS >= 100),
reference vs 5 seeds; bottom = MSE over the same points of (model trace - reference trace) per seed.
Only lambdas with >= 200 valid test points are drawn."""
from pathlib import Path
import json
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
z = np.load(HERE/'trace_error_vs_reference.npz'); meta = json.loads((HERE/'trace_error_vs_reference.json').read_text())
names = list(meta); cols = plt.cm.viridis(np.linspace(0, 0.85, 5))
fig, ax = plt.subplots(2, len(names), figsize=(3.3*len(names), 6.4), sharex=True)
for k, n in enumerate(names):
    lam, Fref, Rref, ess, F, R = (z[f'{n}__{q}'] for q in ('lam', 'Fref', 'Rref', 'ess', 'F', 'R'))
    ok = ess >= 100; keep = ok.sum(0) >= 200
    m = lambda A: np.array([A[ok[:, j], j].mean() if keep[j] else np.nan for j in range(len(lam))])
    a = ax[0, k]
    for s in range(5):
        a.plot(lam, m(F[s]), color=cols[s], lw=1.4, label=f'seed {s}')
    a.plot(lam, m(Fref), 'k--', lw=2, label='data-based reference')
    a.axhline(meta[n]['d'], color='gray', ls='-.', lw=1); a.set_title(f"{n} (d = {meta[n]['d']:.0f})")
    a.set_xscale('log'); a.grid(alpha=.3)
    b = ax[1, k]
    for s in range(5):
        e = np.array([((R[s][:, j] - Rref[:, j])**2)[ok[:, j]].mean() if keep[j] else np.nan for j in range(len(lam))])
        b.plot(lam, e, color=cols[s], lw=1.4, marker='o', ms=3)
    b.set_xscale('log'); b.set_yscale('log'); b.set_ylim(1e-3, 5); b.grid(alpha=.3); b.set_xlabel('λ')
ax[0, 0].set_ylabel('Full LID, mean over test points'); ax[1, 0].set_ylabel('MSE of Jacobian trace\n(model − reference)²')
ax[0, 0].legend(fontsize=7, loc='lower left')
fig.suptitle('Reference: posterior over 101 000 stored non-test points; shown are λ where ≥ 200 test points have posterior effective sample size ≥ 100', fontsize=10)
fig.tight_layout(); fig.savefig(HERE/'trace_error_vs_reference.png', dpi=110)
