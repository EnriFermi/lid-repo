"""Plot loss_by_t_b2_v2.json: held-out loss vs lam (t = 1/(1+lam)) for the trained model and for its analytic part alone,
and their ratio. Shaded per nu: lam in [5, 20] / s_d, the clean-point readout window (the Gaussian model reads ~d at lam ~ 5-20;
heavy-tail clean-point curves collapse in lam * s_d).
  python -B plot_loss_by_t_b2_v2.py -> loss_by_t_b2_v2.png
"""
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
H = Path(__file__).resolve().parent
d = json.loads((H/'loss_by_t_b2_v2.json').read_text()); lam = np.array(d['lam'])
SD = {'2.5': 0.0128, '3': 0.0181, '5': 0.0313, '10': 0.0511, '30': 0.0952, 'inf': 1.0}
cols = dict(zip(SD, plt.cm.viridis(np.linspace(0, 0.9, 6))))
fig, axs = plt.subplots(2, 2, figsize=(15, 8.5), sharex=True)
for row, h in enumerate(['v', 's']):
    a, b = axs[row, 0], axs[row, 1]
    for j, (nu, sd) in enumerate(SD.items()):
        r = d['cells'][f'b2_n{nu}']; net, ana = np.array(r[f'net_{h}']), np.array(r[f'ana_{h}'])
        a.plot(lam, net, color=cols[nu], lw=1.8, label=f'ν = {nu}: model')
        a.plot(lam, ana, color=cols[nu], lw=1.2, ls='--', label=f'ν = {nu}: analytic part only')
        b.plot(lam, net/ana, color=cols[nu], lw=1.8, label=f'ν = {nu}')
        b.axvspan(5/sd, 20/sd, ymin=0.02+0.03*j, ymax=0.05+0.03*j, color=cols[nu], alpha=0.9)
    a.set_yscale('log'); a.set_xscale('log'); a.grid(alpha=0.25)
    a.set_ylabel(f"held-out L_{h}" + (" (velocity)" if h == 'v' else " (score)"))
    b.set_xscale('log'); b.set_ylim(0, 1.15); b.axhline(1, color='k', lw=0.8, ls=':'); b.grid(alpha=0.25)
    b.set_ylabel(f'L_{h}(model) / L_{h}(analytic part only)')
axs[0, 0].legend(fontsize=6.5, ncol=2); axs[0, 1].legend(fontsize=8, loc='upper left')
axs[0, 1].set_title('ratio; coloured bars at the bottom: clean-point readout window λ ∈ [5, 20]/s_d per ν', fontsize=9)
for a in axs[1]:
    a.set_xlabel('λ = (1−t)/t')
    top = a.secondary_xaxis('top', functions=(lambda l: 1/(1+l), lambda t: (1-t)/t))
    top.set_xlabel('t'); top.set_ticks([0.999, 0.99, 0.9, 0.5, 0.1, 0.01, 0.001])
fig.suptitle('Arrows grid v2, β = 2, seed 0: held-out loss vs λ, 500 val images, noise from each cell\'s law; model vs its analytic part alone', fontsize=10)
fig.tight_layout(); fig.savefig(H/'loss_by_t_b2_v2.png', dpi=110)
