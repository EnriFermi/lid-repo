"""Short spiral runs of the winner recipe (packed_train.py) vs the full-length winner, the 5 pilots (final weights)
and the exact reference. Data: Full LID curves (protocol readout, lid_eval.py / lid_curves.py) on the 1000 spiral test
points at the 29 common lambdas; exact reference Full_ref = E[||X - x||^2]/lam^2 under the generating law
(seed_pilot/exact_reference.npz, key 'spiral__Fref').
(a) mean over the 1000 test points of Full(x, lam) vs lam; (b) MAE(lam) = mean over test points x of
|Full(x, lam) - Full_ref(x, lam)| (log y). Prints the MAE table and the FM losses.

  .venv/bin/python -B plot_short_runs.py --pack <pack_dir> --prefix <lid name prefix>
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
AR = Path('/home/coder/project/lid-repo/paper/notes/spiral_autoresearch_20261120')
SP = Path('/home/coder/project/lid-repo/paper/notes/prior_pointiness_20261119/seed_pilot')
PILOT0 = SP/'runs/rectified_flow/seed{}/e1__e1_spiral_pca__coefficients'
LAMS = (0.0039, 0.0095, 0.023, 0.056, 0.137, 0.33, 0.81, 1.98, 4.8)


def main():
    p = argparse.ArgumentParser(); p.add_argument('--pack', type=Path, required=True)
    p.add_argument('--prefix', required=True); p.add_argument('--out', default='short_runs_lid.png')
    a = p.parse_args()
    ref = np.load(SP/'exact_reference.npz')
    Fref, lam = ref['spiral__Fref'], ref['spiral__lam']
    # order checks: reference grid = protocol grid; reference model curves = the pilots' stored test curves, whose
    # query_ids are 0..999 (the order lid_curves.py / lid_eval.py use: all test features in file order)
    for s in range(5):
        with np.load(Path(str(PILOT0).format(s))/'test_scale_curves.npz') as z:
            assert np.allclose(z['common_scales'], lam)
            assert np.allclose(ref['spiral__F'][s], z['common_prediction']), f'reference order differs (seed {s})'
        with np.load(Path(str(PILOT0).format(s))/'test_predictions.npz') as z:
            assert np.array_equal(z['query_ids'], np.arange(1000))
    res = json.load(open(a.pack/'result.json'))
    S = res['steps']
    runs = []  # (label, curves npz, colour, style, width)
    lr_groups = sorted({m['lr'] for m in res['members']})
    cols = {lr_groups[0]: plt.cm.viridis([0.05, 0.2, 0.35]), lr_groups[-1]: plt.cm.viridis([0.5, 0.62, 0.74])}
    for m in res['members']:
        name = f"{a.prefix}_lr{m['lr']:.0e}_s{m['seed']}".replace('e-0', 'e-')
        side = '' if m['lr'] == lr_groups[0] else ' (side comparison)'
        runs.append((f"{S:,} steps, LR {m['lr']:.0e}, seed {m['seed']}{side}", HERE/'lid_curves'/f'{name}.npz',
                     cols[m['lr']][m['seed'] % 3], '-' if m['lr'] == lr_groups[0] else '--', 1.6, m))
    runs.append(('full winner: 935k steps, LR 3e-4, seed 0', AR/'results/lid_curves/f_b4096_lr3e-4_s0.npz',
                 plt.cm.viridis(0.9), '-', 2.4, None))
    for s in range(5):
        runs.append((f'pilots (canonical, 128k steps, b256), final weights' if s == 0 else None,
                     AR/f'results/lid_curves/pilot_s{s}_final.npz', '0.6', '-', 1.0, None))

    fig, ax = plt.subplots(1, 2, figsize=(15, 5.6))
    idx = [int(np.argmin(np.abs(lam - v))) for v in LAMS]
    print('MAE vs exact reference Full over the 1000 test points, at lambda =', ' '.join(f'{lam[i]:.4g}' for i in idx))
    for lab, path, c, ls, lw, m in runs:
        z = np.load(path)
        assert np.allclose(z['scales'], lam)
        F = z['prediction']
        mae = np.abs(F - Fref).mean(0)
        ax[0].plot(lam, F.mean(0), color=c, ls=ls, lw=lw, label=lab)
        ax[1].plot(lam, mae, color=c, ls=ls, lw=lw, label=lab)
        tag = lab if lab else '  (pilot)'
        print(f'  {path.stem:28s}', ' '.join(f'{mae[i]:7.3f}' for i in idx),
              f'| mean over all 29: {mae.mean():.3f}' + (f"  [{tag}]" if lab else ''))
    ax[0].plot(lam, Fref.mean(0), color='k', ls=(0, (5, 3)), lw=1.8, label='exact reference')
    ax[0].axhline(1.0, color='k', ls=':', lw=1, label='d = 1')
    ax[1].plot([], [], color='k', ls=(0, (5, 3)), lw=1.8)
    for a_ in ax:
        a_.set_xscale('log'); a_.set_xlabel('lambda (noise scale, protocol grid)'); a_.grid(alpha=.25)
    ax[0].set_ylabel('mean Full LID estimate over 1000 test points')
    ax[0].set_title('(a) mean Full curve, spiral test points')
    ax[1].set_yscale('log'); ax[1].set_ylabel('MAE vs exact reference Full (mean |Full - Full_ref| over test points)')
    ax[1].set_title('(b) error vs exact reference per lambda')
    ax[0].legend(fontsize=7.5, loc='upper left')
    fig.tight_layout(); fig.savefig(HERE/a.out, dpi=110)
    print('saved', HERE/a.out)
    print('FM losses (64 shared draws per point; EMA weights at the last step):')
    for lab, path, c, ls, lw, m in runs:
        if m is not None:
            print(f"  LR {m['lr']:.0e} seed {m['seed']}: holdout {m['holdout_loss']:.5f}  test {m['test_loss']:.5f}  "
                  f"train loss last 2000 steps {m['train_loss_last']:.5f}")
    w = json.load(open(AR/'runs/f_b4096_lr3e-4_s0/result.json'))
    print(f"  full winner (935k steps, LR 3e-4, seed 0): holdout {w['holdout_loss']:.5f}  test {w['test_loss']:.5f}")


if __name__ == '__main__':
    main()
