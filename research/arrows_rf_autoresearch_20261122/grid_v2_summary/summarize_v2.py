"""Interim summary of grid_runs_v2 (corrected per-noise analytic part).
Per cell: test MAE of Full and Response at the holdout-selected lambda* (labels used for selection), mean over finished seeds,
and the mean test curves mean_x |T(x, lam) - d(x)| over lam for each LID k (d = 6k).
Trivial reference: predicting 0 gives MAE = mean(6k) = 15.
  python -B summarize_v2.py -> summary_v2.json, mae_heatmap_v2.png, curves_v2.png
"""
import json, glob, collections
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
H = Path(__file__).resolve().parent; G = H.parent/'grid_runs_v2'
BET = ['2', '3', '4', '8']; NUS = ['2.5', '3', '5', '10', '30', 'inf']
R = collections.defaultdict(list); C = collections.defaultdict(list)
for f in sorted(G.glob('*/seed*/result.json')):
    cell = f.parent.parent.name; R[cell].append(json.loads(f.read_text())); C[cell].append(np.load(f.parent/'curves.npz'))
out = {}
for cell, rs in R.items():
    out[cell] = dict(n_seeds=len(rs), lam_star=[r['selected_lambda'] for r in rs],
                     full=None if rs[0]['test_full_mae'] is None else float(np.mean([r['test_full_mae'] for r in rs])),
                     resp=float(np.mean([r['test_response_mae'] for r in rs])))
(H/'summary_v2.json').write_text(json.dumps(out, indent=1))
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for a, key, ttl in [(ax[0], 'full', 'Full'), (ax[1], 'resp', 'Response')]:
    M = np.array([[out.get(f'b{b}_n{n}', {}).get(key, np.nan) or np.nan for n in NUS] for b in BET])
    im = a.imshow(M, cmap='viridis_r', vmin=2, vmax=16)
    for i in range(4):
        for j in range(6):
            c = out.get(f'b{BET[i]}_n{NUS[j]}')
            if c and np.isfinite(M[i, j]):
                a.text(j, i, f"{M[i, j]:.1f}\n({c['n_seeds']})", ha='center', va='center', fontsize=7, color='k' if M[i, j] < 9 else 'w')
    a.set_xticks(range(6)); a.set_xticklabels(NUS); a.set_yticks(range(4)); a.set_yticklabels(BET)
    a.set_xlabel('ν'); a.set_ylabel('β'); a.set_title(f'test MAE of {ttl} at holdout-selected λ*\n(mean over seeds, n in brackets; 15 = predicting 0)', fontsize=9)
    plt.colorbar(im, ax=a, fraction=0.03)
b = out.get('binf_ninf'); fig.suptitle(f"Arrows grid v2 (corrected analytic part), 2000 test images; ball: Response MAE {b['resp']:.1f}" if b else 'Arrows grid v2', fontsize=10)
fig.tight_layout(); fig.savefig(H/'mae_heatmap_v2.png', dpi=130)
cells = ['b2_n2.5', 'b2_n5', 'b2_ninf', 'b4_n5', 'b8_n5', 'b8_ninf', 'binf_ninf']
fig, axs = plt.subplots(2, len(cells), figsize=(3.0*len(cells), 6), sharex=True)
cols = plt.cm.viridis(np.linspace(0, 0.9, 4))
for j, cell in enumerate(cells):
    if cell not in C: continue
    for i, key in enumerate(['test_full', 'test_response']):
        a = axs[i, j]
        if key not in C[cell][0].files: a.set_axis_off(); continue
        for k in range(1, 5):
            vals = np.mean([z[key][z['test_target'] == 6*k].mean(0) for z in C[cell]], 0)
            a.plot(C[cell][0]['scales'], vals, color=cols[k-1], label=f'd={6*k}'); a.axhline(6*k, color=cols[k-1], ls=':', lw=0.8)
        a.set_xscale('log'); a.set_yscale('symlog', linthresh=1); a.set_ylim(-1e3, 1e3)
        a.set_title(f"{cell} {'Full' if i == 0 else 'Response'}", fontsize=9)
        if i == 1: a.set_xlabel('λ')
axs[0, 0].legend(fontsize=7)
fig.suptitle('mean test readout per true LID d (dotted = d), mean over finished seeds', fontsize=10)
fig.tight_layout(); fig.savefig(H/'curves_v2.png', dpi=110)
print(json.dumps({k: (v['n_seeds'], v['full'] and round(v['full'], 2), round(v['resp'], 2)) for k, v in sorted(out.items())}))
