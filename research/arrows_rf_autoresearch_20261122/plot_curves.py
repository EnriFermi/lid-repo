"""lid_curves_base_vs_winner.png: mean Full and mean Response vs lambda per number of arrows k (test images, first
2000, 16 probes; curves_test.npz), base dashed, winner solid, nominal 6k dotted; selected lambda marked.
There is no exact curve for Arrows: 6k is the generator's nominal label.

  python -B plot_curves.py --base runs/base --winner runs/<winner> [--split test|val]
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import common as C


def load(run, split):
    if split == 'test':
        z = np.load(run/'curves_test.npz'); sel = json.loads((run/'test.json').read_text())['selected_lambda']
        return z['scales'], z['full'], z['response'], z['target'], sel
    z = np.load(run/'curves_sel.npz'); sel = json.loads((run/'eval.json').read_text())['selected_lambda']
    return z['scales'], z['val_full'], z['val_response'], z['val_target'], sel


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--base', type=Path, required=True); p.add_argument('--winner', type=Path, required=True)
    p.add_argument('--split', default='test'); p.add_argument('--out', type=Path)
    a = p.parse_args()
    out = a.out or C.HERE/f'lid_curves_base_vs_winner_{a.split}.png'
    cols = plt.cm.viridis(np.linspace(0.0, 0.85, 4))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, (ri, name) in zip(axes, [(1, 'Full'), (2, 'Response')]):
        for run, ls, tag in ((a.base, '--', 'base'), (a.winner, '-', 'winner')):
            d = load(run, a.split)
            lam, Y, y, sel = d[0], d[ri], d[3], d[4]
            for k in range(1, 5):
                m = Y[y == 6*k].mean(0)
                ax.plot(lam, np.clip(m, 1e-1, None), ls, color=cols[k-1], lw=1.6,
                        label=f'{tag}, k={k}' if True else None)
            ax.axvline(sel, color='0.5', ls=ls, lw=0.8)
        for k in range(1, 5):
            ax.axhline(6*k, color=cols[k-1], ls=':', lw=1.0)
        ax.set_xscale('log'); ax.set_yscale('log')
        ax.set_xlabel('λ (noise RMS per coordinate, normalized units)')
        ax.set_title(f'mean {name} per k ({a.split} images); dotted: nominal 6k; vertical: selected λ', fontsize=9)
        ax.grid(alpha=0.25, lw=0.5)
    axes[0].set_ylabel('mean estimate')
    axes[1].legend(fontsize=7, ncol=2, loc='upper right')
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print(out)


if __name__ == '__main__':
    main()
