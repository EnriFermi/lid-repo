"""samples_base_vs_winner.png: 64 real images | 64 base samples | 64 winner samples (8x8 grids, 2x nearest upscale).

  python -B plot_samples.py --base runs/base --winner runs/<winner> [--winner-label ...]
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import common as C


def grid(imgs):
    imgs = np.asarray(imgs[:64])
    pad = np.full((64, 34, 34, 3), 255, np.uint8)
    pad[:, 1:33, 1:33] = imgs
    return pad.reshape(8, 8, 34, 34, 3).transpose(0, 2, 1, 3, 4).reshape(272, 272, 3)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--base', type=Path, required=True); p.add_argument('--winner', type=Path)
    p.add_argument('--out', type=Path, default=C.HERE/'samples_base_vs_winner.png')
    a = p.parse_args()
    vraw, vlid = C.load_split('val')
    panels = [('real (val images)', vraw[:64], None)]
    for tag, d in (('base', a.base), ('winner', a.winner)):
        if d is None:
            continue
        ev = json.loads((d/'eval.json').read_text()) if (d/'eval.json').exists() else {}
        sm = ev.get('samples', {})
        sub = (f"counted arrows: mean {sm['mean_count_gen']:.2f} (real {sm['mean_count_real']:.2f}), "
               f"L1 hist {sm['count_l1']:.2f}") if sm else ''
        panels.append((f'{tag}: {d.name}', np.load(d/'samples.npy'), sub))
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2*len(panels), 5.8))
    axes = np.atleast_1d(axes)
    for ax, (title, imgs, sub) in zip(axes, panels):
        ax.imshow(grid(imgs), interpolation='nearest')
        ax.set_title(title, fontsize=11)
        if sub:
            ax.set_xlabel(sub, fontsize=8.5)
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(a.out, dpi=130)
    print(a.out)


if __name__ == '__main__':
    main()
