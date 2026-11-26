"""All LID curves of the spiral task in the winner beta x nu grid on one plot.

Per trained model (source beta, nu; seed 0-2): mean over the 1000 test points x of Full(x, lambda) at the 29 protocol
scales (test_scale_curves.npz common_prediction; the ball has no Full: its Response, common_response). Colour = nu,
line style = beta. Black: exact Full for Gaussian noise at the same 1000 test points (seed_pilot/exact_reference.npz,
generator-based posterior; exact curves for the other sources are not computed). Grey line: d = 1; dotted: lambda = 1.
Output: spiral_lid_curves.png
"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

HERE = Path(__file__).resolve().parent
TASK = 'e1__e1_spiral_pca__coefficients'
BETAS = {'2': '-', '3': '--', '4': '-.', '8': ':'}
NUS = ['2.5', '3', '5', '10', '30', 'inf']
cols = dict(zip(NUS, plt.cm.viridis(np.linspace(0, 0.85, len(NUS)))))
ex = np.load(HERE.parent/'seed_pilot/exact_reference.npz')
lam_ex, F_ex = ex['spiral__lam'], ex['spiral__Fref']

fig, ax = plt.subplots(figsize=(15, 8.5))
n = 0
for c in sorted((HERE/'runs').glob(f'*/seed*/{TASK}/complete.json')):
    src = c.parts[-4]; b, nu = src[1:].split('_n')
    s = np.load(c.parent/'test_scale_curves.npz'); lam = s['common_scales']
    assert np.allclose(lam, lam_ex)
    if b == 'inf':
        ax.semilogx(lam, s['common_response'].mean(0), color='0.55', lw=1.3, ls=(0, (6, 2, 1, 2)), alpha=0.9)
    else:
        ax.semilogx(lam, s['common_prediction'].mean(0), color=cols[nu], ls=BETAS[b], lw=1.3, alpha=0.85)
    n += 1
ax.semilogx(lam_ex, F_ex.mean(0), color='k', lw=3, label='exact Full, Gaussian noise')
ax.axhline(1, color='0.5', lw=1); ax.axvline(1, color='0.5', lw=0.8, ls=':')
ax.set_xlabel('λ (noise scale)', fontsize=12); ax.set_ylabel('LID estimate, mean over 1000 test points', fontsize=12)
ax.set_xlim(lam[0], lam[-1]); ax.grid(alpha=0.25, which='both')
h1 = [Line2D([], [], color=cols[v], lw=2.2, label=f'ν = {"∞" if v == "inf" else v}') for v in NUS]
h2 = [Line2D([], [], color='0.2', ls=st, lw=1.6, label=f'β = {b}') for b, st in BETAS.items()]
h3 = [Line2D([], [], color='0.55', ls=(0, (6, 2, 1, 2)), lw=1.6, label='ball (β = ∞), Response'),
      Line2D([], [], color='k', lw=3, label='exact Full, Gaussian noise'), Line2D([], [], color='0.5', lw=1, label='true LID d = 1')]
leg = ax.legend(handles=h1, loc='upper right', title='colour', fontsize=10); ax.add_artist(leg)
leg2 = ax.legend(handles=h2, loc='upper right', bbox_to_anchor=(0.89, 1.0), title='line style', fontsize=10); ax.add_artist(leg2)
ax.legend(handles=h3, loc='upper right', bbox_to_anchor=(0.775, 1.0), fontsize=10)
ax.set_title(f'Spiral (d = 1): all {n} trained models of the β × ν grid (3 seeds per source; Full, the ball: Response); '
             'winner recipe, 70k steps', fontsize=12)
fig.tight_layout()
fig.savefig(HERE/'spiral_lid_curves.png', dpi=130)
print(HERE/'spiral_lid_curves.png', n, 'models')
