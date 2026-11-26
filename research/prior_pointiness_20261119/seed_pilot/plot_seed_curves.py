"""Test-mean Full (or Response) LID curve vs lambda for every training seed, one panel per task.

Curve of seed s: m_s(lambda) = mean over the 1000 test points of the readout at scale lambda
(runs/rectified_flow/seed<s>/<cell>/test_scale_curves.npz, common 29-point grid). Dot = lambda selected on the
holdout split; legend = test MAE of the readout at that lambda. Dashed line = true LID d.

  /home/coder/project/lid-repo/.venv/bin/python plot_seed_curves.py [--readout full|response] [--runs DIR] [--out PNG]
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
CELLS = [('e1__e1_spiral_pca__coefficients', 'spiral'), ('e2__e2_uniform_pca__coefficients', 'uniform'),
         ('e6__e6_exp_pca__coefficients', 'exp'), ('e7__e7_crescent_moon_radius3.0__coefficients', 'crescent'),
         ('e8__e8_gaussian4_pca__coefficients', 'gaussian4'), ('e8__e8_spaghetti_pca__coefficients', 'spaghetti'),
         ('e8__e8_sphere4_pca__coefficients', 'sphere4')]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--readout', choices=['full', 'response'], default='full')
    p.add_argument('--runs', type=Path, default=HERE/'runs/rectified_flow')
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    out = a.out or HERE/f'seed_curves_{a.readout}.png'
    key = 'common_prediction' if a.readout == 'full' else 'common_response'
    seeds = sorted(int(d.name[4:]) for d in a.runs.glob('seed*'))
    colors = plt.cm.viridis(np.linspace(0, 0.85, len(seeds)))      # viridis, without the palest yellow
    fig, axes = plt.subplots(2, 4, figsize=(17, 8.2), constrained_layout=True)
    for ax, (cell, name) in zip(axes.flat, CELLS):
        d = None
        for s, col in zip(seeds, colors):
            run = a.runs/f'seed{s}'/cell
            if not (run/'complete.json').is_file():
                continue
            c = json.loads((run/'complete.json').read_text())
            with np.load(run/'test_scale_curves.npz') as z:
                lam, m = z['common_scales'], z[key].mean(0)
            with np.load(run/'test_predictions.npz') as z:
                d = float(np.unique(z['target'])[0])
            i = int(np.argmin(abs(lam-c['selected_lambda'])))
            mae = c['metrics'][a.readout]['mae']
            ax.plot(lam, m, color=col, lw=2.2 if s == 0 else 1.6, zorder=3,
                    label=f"seed {s}{' (paper)' if s == 0 else ''}: MAE {mae:.3f}")
            ax.plot(lam[i], m[i], 'o', ms=8, color=col, mec='white', mew=1.5, zorder=4)
        ax.axhline(d, color='0.35', ls='--', lw=1.2, zorder=2)
        ax.set_xscale('log'); ax.set_ylim(bottom=0)
        ax.set_title(f'{name}   (d = {d:g})', fontsize=12)
        ax.grid(alpha=.25, lw=.6); ax.spines[['top', 'right']].set_visible(False)
        ax.legend(fontsize=8.5, frameon=False, loc='upper right')
        ax.set_xlabel('λ (noise scale)')
        ax.set_ylabel(f"{'Full' if a.readout == 'full' else 'Response'}, mean over 1000 test points")
    ax = axes.flat[-1]; ax.axis('off')
    ax.text(0.02, 0.95, f"Rectified flow, {len(seeds)} training seeds\n(same data split)\n\n"
            "line: curve of one seed\ndot: λ selected on the holdout\nset" + (" (by Full)" if a.readout == 'response' else "") + "; legend MAE is at that λ\n"
            "dashed: true dimension d", va='top', fontsize=11, transform=ax.transAxes)
    fig.savefig(out, dpi=130)
    print(out)


if __name__ == '__main__':
    main()
