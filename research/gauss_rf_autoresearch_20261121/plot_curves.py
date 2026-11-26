"""LID curves (mean over points) of chosen variants vs the exact curves vs the baseline seeds, all 7 tasks.

  python -B plot_curves.py --split sel|test --variants pack/variant[,pack/variant] --out plots/NAME.png [--err]
Rows: Response (T) and Full (F); columns: tasks. --err plots the mean |error| per lambda instead of the curves.
Colours: viridis (baseline seeds dark, variants light); exact = black dashed.
"""
import argparse
import json
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import common as C
import summarize as SM


def load_variant(split, pv):
    packs, var = pv.split('/')                # PACK1+PACK2/variant merges the seeds of several packs
    out = defaultdict(dict)
    for rj in sorted(f for pack in packs.split('+') for f in (C.HERE/'runs'/pack).glob('*/result.json')):
        r = json.loads(rj.read_text())
        if r['variant'] != var:
            continue
        f = rj.parent/('selection.npz' if split == 'sel' else 'test256.npz')
        if not f.is_file():
            continue
        z = np.load(f)
        out[r['task']][r['seed']] = (z['T'], z['F'])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--split', default='sel'); p.add_argument('--variants', required=True)
    p.add_argument('--out', required=True); p.add_argument('--err', action='store_true')
    p.add_argument('--labels', default='')
    a = p.parse_args()
    refs = SM.references(a.split)
    bz = np.load(C.HERE/('results/baseline_curves.npz' if a.split == 'sel' else 'results/baseline_test256.npz'))
    pvs = a.variants.split(',')
    labels = a.labels.split(',') if a.labels else pvs
    vs = [load_variant(a.split, pv) for pv in pvs]
    shorts = [s for _, _, s in C.TASKS]
    cmap = plt.get_cmap('viridis')
    fig, axes = plt.subplots(2, 7, figsize=(28, 8))
    for j, s in enumerate(shorts):
        Tr, Fr, lam = refs[s]
        for i, (key, ref) in enumerate((('T', Tr), ('F', Fr))):
            ax = axes[i, j]
            idx = 0 if key == 'T' else 1
            if not a.err:
                ax.plot(lam, ref.mean(0), 'k--', lw=2, label='exact', zorder=10)
            for sd in range(3):
                c = bz[f'{s}__s{sd}__{key}']
                y = np.abs(c-ref).mean(0) if a.err else c.mean(0)
                ax.plot(lam, y, color=cmap(0.05+0.12*sd), lw=1.2, alpha=0.9, label='baseline (grid) seed %d' % sd)
            for vi, (v, lab) in enumerate(zip(vs, labels)):
                col = cmap(0.55+0.4*vi/max(1, len(vs)-1)) if len(vs) > 1 else cmap(0.8)
                for sd, curves in sorted(v.get(s, {}).items()):
                    c = curves[idx]
                    y = np.abs(c-ref).mean(0) if a.err else c.mean(0)
                    ax.plot(lam, y, color=col, lw=1.6, ls='-' if sd == 0 else (':' if sd == 1 else '-.'),
                            label=f'{lab} seed {sd}')
            ax.set_xscale('log')
            if a.err:
                ax.set_yscale('log')
            ax.axvline(1.0, color='0.8', lw=0.8)
            ax.set_title(f'{s} — {"Response" if key == "T" else "Full"}' + (' |err|' if a.err else ''))
            if j == 0:
                ax.set_ylabel('mean |model - exact|' if a.err else 'mean over points')
            if i == 1:
                ax.set_xlabel('lambda')
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=6, fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(C.HERE/a.out, dpi=80)
    print(C.HERE/a.out)


if __name__ == '__main__':
    main()
