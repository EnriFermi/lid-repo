"""Figures of the spiral autoresearch (viridis colours).

  results/overview.png  : holdout loss (fixed K = 64 draws per point) of every evaluated model, one dot per model/seed
  results/by_t.png      : where the gain comes from: mean paired difference (model - replica) per t-bin
  results/lid_curves.png: Full LID test curves (mean over 1000 test points per lambda), pilot seeds vs final models

  .venv/bin/python -B paper/notes/spiral_autoresearch_20261120/plots.py [--final-prefix f_b16384]
"""
import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

HERE = common.HERE; RES = HERE/'results'
EDGES = [0.001, 0.01, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99, 0.999, 1.0001]


def L(path):
    return np.load(path)['ls'].astype(np.float64)


def overview():
    base = json.load(open(RES/'baseline_eval.json'))['holdout']
    rows = []  # (group, label, value)
    for s in range(5):
        rows.append(('pilot, selected', f'pilot s{s}, selected', base[f'pilot_s{s}_selected']['mean']))
    for s in range(5):
        rows.append(('pilot, final weights', f'pilot s{s}, final', base[f'pilot_s{s}_final']['mean']))
    groups = [('replica', 'canonical recipe, train.py'), ('p1_', 'phase 1 (budget B/8)'), ('p2_', 'phase 2 (budget B/8)'),
              ('f_', 'full budget B')]
    for pre, g in groups:
        for d in sorted((HERE/'runs').glob(pre + '*')):
            if (d/'result.json').exists():
                r = json.load(open(d/'result.json'))
                rows.append((g, d.name, r['holdout_loss']))
    names = list(dict.fromkeys(r[0] for r in rows))
    cols = dict(zip(names, plt.cm.viridis(np.linspace(0, 0.85, len(names)))))
    fig, ax = plt.subplots(figsize=(9, 0.26*len(rows) + 1.2), constrained_layout=True)
    y = np.arange(len(rows))[::-1]
    for yi, (g, lab, v) in zip(y, rows):
        ax.plot(v, yi, 'o', ms=7, color=cols[g], mec='white', mew=1)
    ax.set_yticks(y); ax.set_yticklabels([f'{lab}' for g, lab, v in rows], fontsize=8)
    for g in names:
        ax.plot([], [], 'o', color=cols[g], label=g)
    ax.legend(fontsize=8, frameon=False, loc='lower right')
    ax.set_xlabel('holdout FM loss, 64 fixed draws per point (lower is better)')
    ax.grid(axis='x', alpha=.3, lw=.6); ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(RES/'overview.png', dpi=130)


def by_t(final_prefix):
    ref = L(HERE/'runs'/'replica_canon_s0'/'losses_holdout.npz')
    t, _ = common.eval_draws(ref.shape[1], 30, device='cpu'); t = t.double().numpy()
    series = [('5 pilot checkpoints, selected (mean)', np.mean([L(RES/f'losses_pilot_s{s}_selected_holdout.npz') for s in range(5)], 0)),
              ('5 pilot checkpoints, final weights (mean)', np.mean([L(RES/f'losses_pilot_s{s}_final_holdout.npz') for s in range(5)], 0))]
    fin = sorted((HERE/'runs').glob(final_prefix + '*'))
    fin = [d for d in fin if (d/'losses_holdout.npz').exists()]
    if fin:
        series.append((f'winner, full budget (mean of {len(fin)} seeds)', np.mean([L(d/'losses_holdout.npz') for d in fin], 0)))
    series.append(('empirical Bayes over fit points (t < 0.95 only)', L(RES/'losses_empirical_bayes_holdout.npz')))
    cols = plt.cm.viridis(np.linspace(0, 0.85, len(series)))
    centers, labels = [], []
    for a, b in zip(EDGES[:-1], EDGES[1:]):
        labels.append(f'{a:g}-{min(b, 1):g}')
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), constrained_layout=True)
    x = np.arange(len(labels))
    for (name, ls), c in zip(series, cols):
        diff, contrib = [], []
        for a, b in zip(EDGES[:-1], EDGES[1:]):
            m = (t >= a) & (t < b)
            ok = not (name.startswith('empirical') and a >= 0.95)
            diff.append((ls[m] - ref[m]).mean() if ok else np.nan)
            contrib.append((ls[m] - ref[m]).sum()/ref.size*1e4 if ok else np.nan)
        axes[0].plot(x, diff, '-o', color=c, lw=2, ms=6, label=name)
        axes[1].plot(x, contrib, '-o', color=c, lw=2, ms=6, label=name)
    for ax in axes:
        ax.axhline(0, color='0.4', lw=1)
        ax.set_xticks(x); ax.set_xticklabels(labels, rotation=40, fontsize=8)
        ax.set_xlabel('t-bin of the evaluation draws (t ~ U[0.001, 1]; lambda = (1-t)/t)')
        ax.grid(alpha=.3, lw=.6); ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('mean loss difference to the replica in the bin')
    axes[0].set_yscale('symlog', linthresh=1e-3)
    axes[1].set_ylabel('contribution to the total difference, 1e-4')
    axes[0].legend(fontsize=8, frameon=False)
    fig.suptitle('Holdout: model minus canonical-recipe replica (paired, same 64 draws per point); below 0 = better', fontsize=11)
    fig.savefig(RES/'by_t.png', dpi=130)


def lid(final_prefix):
    D = RES/'lid_curves'
    fin = sorted(D.glob(final_prefix + '*.npz'))
    if not fin:
        return
    sel = json.load(open(RES/'lid_selection.json')) if (RES/'lid_selection.json').exists() else {}
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6), constrained_layout=True)
    pil = []
    for s in range(5):
        with np.load(common.pilot_dir(s)/'test_scale_curves.npz') as z:
            lam, m = z['common_scales'], z['common_prediction'].mean(0)
        pil.append((f'pilot_s{s}_selected', m))
    cols = plt.cm.viridis(np.linspace(0, 0.9, 6))
    groups = [('5 pilot seeds, protocol-selected weights', pil, cols[0], '-', 1.3),
              ('5 pilot seeds, final weights', [(p.stem, np.load(p)['prediction'].mean(0)) for p in sorted(D.glob('pilot_s*_final.npz'))], cols[1], '--', 1.3),
              ('replica of the canonical recipe (train.py)', [(p.stem, np.load(p)['prediction'].mean(0)) for p in sorted(D.glob('replica_canon_s0.npz'))], cols[2], '-', 2.0),
              ('same recipe without TF32 (FP32, 1 seed)', [(p.stem, np.load(p)['prediction'].mean(0)) for p in sorted(D.glob('f_b4096_fp32_s*.npz'))], cols[3], '--', 2.0),
              ('same recipe, peak LR 3e-4 (%d seed(s))' % len(list(D.glob('f_b4096_lr3e-4_s*.npz'))), [(p.stem, np.load(p)['prediction'].mean(0)) for p in sorted(D.glob('f_b4096_lr3e-4_s*.npz'))], cols[4], ':', 2.2),
              (f'peak LR 1e-3, TF32, full budget ({len(fin)} seeds)', [(p.stem, np.load(p)['prediction'].mean(0)) for p in fin], cols[5], '-', 2.4)]
    for ax, xlim in zip(axes, [None, (0.03, 30)]):
        if (D/'empirical_bayes.npz').exists():
            with np.load(D/'empirical_bayes.npz') as z:
                ok = z['scales'] >= 0.03
                ax.plot(z['scales'][ok], z['prediction'].mean(0)[ok], color='0.45', ls=':', lw=2.2,
                        label='empirical Bayes over the 99k fit points (reference; valid for lambda >~ 0.05)')
        for name, curves, c, ls, lw in groups:
            for i, (stem, m) in enumerate(curves):
                mae = sel.get(stem, {}).get('test_mae')
                ax.plot(lam, m, color=c, ls=ls, lw=lw, alpha=.9, label=name if i == 0 else None)
                if stem in sel:
                    j = int(np.argmin(abs(lam - sel[stem]['selected_lambda'])))
                    ax.plot(lam[j], m[j], 'o', ms=7, color=c, mec='white', mew=1.2, zorder=5)
        ax.axhline(1, color='0.2', ls='-.', lw=1)
        ax.set_xscale('log'); ax.set_ylim(0, 3.2)
        if xlim:
            ax.set_xlim(*xlim)
        ax.set_xlabel('lambda (noise scale)'); ax.set_ylabel('Full LID, mean over the 1000 test points')
        ax.grid(alpha=.3, lw=.6); ax.spines[['top', 'right']].set_visible(False)
    axes[0].legend(fontsize=8.5, frameon=False, loc='upper right')
    axes[1].set_title('zoom lambda in [0.03, 30]; dot = lambda chosen by the protocol rule on the holdout curve', fontsize=10)
    fig.suptitle('Spiral (true d = 1, dash-dot line): Full LID curves on the test split, common 29-point lambda grid', fontsize=11)
    fig.savefig(RES/'lid_curves.png', dpi=130)


def main():
    p = argparse.ArgumentParser(); p.add_argument('--final-prefix', default='f_')
    a = p.parse_args()
    overview(); by_t(a.final_prefix); lid(a.final_prefix)


if __name__ == '__main__':
    main()
