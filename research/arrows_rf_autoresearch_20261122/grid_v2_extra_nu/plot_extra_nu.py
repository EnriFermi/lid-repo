"""Grid v2 recipe (lambda-conditioned), beta = 2, seed 0: nu = 30 and inf from grid_runs_v2, nu = 100/300/1000/3000 from runs/.
Rows: Full vs lam, Response vs lam, Response vs lam*s_d. Mean test readout per true d (2000 test images). Grey: holdout-selected lam
(by the same readout). Also a table: test MAE at holdout-selected lam for Full and Response, mean readout per d.
  python -B plot_extra_nu.py -> extra_nu_curves.png, extra_nu_table.json
"""
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
H = Path(__file__).resolve().parent; A = H.parent
CELLS = [('30', A/'grid_runs_v2/b2_n30/seed0'), ('100', H/'runs/b2_n100/seed0'), ('300', H/'runs/b2_n300/seed0'),
         ('1000', H/'runs/b2_n1000/seed0'), ('3000', H/'runs/b2_n3000/seed0'), ('inf', A/'grid_runs_v2/b2_ninf/seed0')]
cols = plt.cm.viridis(np.linspace(0, 0.85, 4))
fig, axs = plt.subplots(3, 6, figsize=(24, 11), sharey=True)
tab = {}
for j, (nu, run) in enumerate(CELLS):
    z = np.load(run/'curves.npz'); r = json.loads((run/'result.json').read_text()); sd = r['s_d']['1'] if '1' in r['s_d'] else r['s_d'][1]
    lam = z['scales']; row = {'s_d': sd}
    for key in ['full', 'response']:
        mh = np.abs(z['holdout_'+key]-z['holdout_target'][:, None]).mean(0); k = int(np.argmin(mh))
        row[key] = dict(lam_star=float(lam[k]), test_mae=float(np.abs(z['test_'+key][:, k]-z['test_target']).mean()),
                        mean_per_d=[round(float(z['test_'+key][z['test_target'] == 6*q, k].mean()), 1) for q in range(1, 5)])
    tab[nu] = row
    for i, (key, xs, xl) in enumerate([('full', lam, 'λ'), ('response', lam, 'λ'), ('response', lam*sd, 'λ·s_d')]):
        a = axs[i, j]
        for q in range(1, 5):
            a.plot(xs, z['test_'+key][z['test_target'] == 6*q].mean(0), color=cols[q-1], lw=1.8, label=f'd = {6*q}')
            a.axhline(6*q, color=cols[q-1], ls=':', lw=1)
        ls = row[key]['lam_star']*(sd if i == 2 else 1)
        a.axvline(ls, color='0.5', lw=1)
        if i == 2:
            a.axvspan(5, 20, color='0.85', zorder=0)
        a.set_xscale('log'); a.set_yscale('symlog', linthresh=1); a.set_ylim(-2e3, 4e5); a.grid(alpha=0.25); a.tick_params(labelleft=True)
        a.set_xlabel(xl)
        a.set_title(f"ν = {nu} (s_d = {sd:.3g}): {'Full' if key == 'full' else 'Response'}\nMAE at holdout-selected λ = {row[key]['test_mae']:.2f} (λ* = {row[key]['lam_star']:.3g})", fontsize=9)
axs[0, 0].legend(fontsize=8); [axs[i, 0].set_ylabel('mean readout (symlog)') for i in range(3)]
fig.suptitle('Arrows, λ-conditioned (grid v2 recipe), β = 2, seed 0: mean readout per true d (dotted = d). Grey line: holdout-selected scale; '
             'grey band (bottom row): Gaussian readout window σ = λ·s_d ∈ [5, 20]', fontsize=11)
fig.tight_layout(); fig.savefig(H/'extra_nu_curves.png', dpi=100)
(H/'extra_nu_table.json').write_text(json.dumps(tab, indent=1))
for nu, r in tab.items():
    print(f"nu={nu:5s} s_d={r['s_d']:.3f} | Full: lam*={r['full']['lam_star']:.3g} MAE={r['full']['test_mae']:.2f} per d={r['full']['mean_per_d']} | "
          f"Resp: lam*={r['response']['lam_star']:.3g} MAE={r['response']['test_mae']:.2f} per d={r['response']['mean_per_d']}")
