"""Compare the packed trainer with the unchanged single-model train.py (outputs of check_runs.sh in check/).
CPU only. Prints: per-step training losses at the start, where the two trajectories separate, running means of the
training loss in windows of 2000 steps with z-scores, final holdout/test losses (paired on common.evaluate's 64
shared draws per point), and EMA-weight distances; then the K = 4 independence checks."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, '/home/coder/project/lid-repo/paper/notes/spiral_autoresearch_20261120')
import common  # noqa: E402

C = HERE/'check'
W = 2000


def sd(path):
    return torch.load(path, map_location='cpu', weights_only=False)


def rel(a, b):
    """||a - b|| / ||a|| over all tensors of two state dicts; and max |a - b|."""
    num = sum(float((a[k].double() - b[k].double()).square().sum()) for k in a)
    den = sum(float(a[k].double().square().sum()) for k in a)
    mx = max(float((a[k] - b[k]).abs().max()) for k in a)
    return (num/den)**0.5, mx


def windows(x):
    n = len(x)//W
    return x[:n*W].reshape(n, W)


def main():
    rdir, pdir = C/'ref_runs'/'ref_s0_20k', C/'packed_k1_s0_20k'
    lr, lp = np.load(rdir/'train_losses.npy').astype(np.float64), np.load(pdir/'train_losses.npy')[:, 0].astype(np.float64)
    rres, pres = json.load(open(rdir/'result.json')), json.load(open(pdir/'result.json'))
    print('== K = 1 packed vs single-model train.py (seed 0, 20k steps, batch 4096, winner recipe)')
    print('first 5 step losses  ref   :', ' '.join(f'{v:.7f}' for v in lr[:5]))
    print('first 5 step losses  packed:', ' '.join(f'{v:.7f}' for v in lp[:5]))
    r = np.abs(lp - lr)/np.abs(lr)
    first = int(np.argmax(r > 1e-3)) if (r > 1e-3).any() else None
    print(f'step-1 relative difference {r[0]:.2e}; first step with relative difference > 1e-3: {first}; '
          f'median relative difference over steps 1-100 / last 1000: {np.median(r[:100]):.2e} / {np.median(r[-1000:]):.2e}')
    wr, wp = windows(lr), windows(lp)
    se = np.sqrt(wr.var(1, ddof=1)/W + wp.var(1, ddof=1)/W)
    z = (wp.mean(1) - wr.mean(1))/se
    print('running mean of the training loss, windows of 2000 steps (window: ref, packed, diff, z = diff/SE):')
    for i in range(len(wr)):
        print(f'  steps {i*W+1:6d}-{(i+1)*W:6d}: {wr[i].mean():.5f} {wp[i].mean():.5f} {wp[i].mean()-wr[i].mean():+.5f} '
              f'z {z[i]:+.2f}')
    print(f'  windows 2+ (after the first 2000 steps): mean z {z[1:].mean():+.2f}, sd z {z[1:].std(ddof=1):.2f}, '
          f'max |z| {np.abs(z[1:]).max():.2f}  (independent windows of an unbiased difference: z ~ N(0, 1))')
    print(f'  mean train loss, last 5000 steps: ref {lr[-5000:].mean():.5f}  packed {lp[-5000:].mean():.5f}')
    for split in ('holdout', 'test'):
        a = np.load(pdir/f'losses_{split}_000.npz')['ls'].astype(np.float64)
        b = np.load(rdir/f'losses_{split}.npz')['ls'].astype(np.float64)
        d, e = common.paired(a, b)
        print(f'{split}: ref {rres[split + "_loss"]:.6f}  packed {pres["members"][0][split + "_loss"]:.6f}  '
              f'paired diff packed - ref {d:+.2e} +- {e:.1e} (SE over points)')
    ref_ck, p1 = sd(rdir/'model.pt'), sd(pdir/'model_000.pt')
    print('ema_state keys identical to train.py --arch canonical:', list(ref_ck['ema_state']) == list(p1['ema_state']),
          '| strict load into PointResidualCore checked at save time')
    print('EMA weights packed vs ref: relative L2 distance %.2e, max |diff| %.2e' % rel(ref_ck['ema_state'], p1['ema_state']))
    print(f"train steps/s in run: ref {rres['train_steps_per_s_in_run']:.1f}, packed {pres['steps_per_s']:.1f}")

    print('\n== K = 4 pack, seeds 0 1 0 2 (spiral)')
    q = C/'packed_k4_s0102_20k'
    qres = json.load(open(q/'result.json'))
    m = [sd(q/f'model_{k:03d}.pt') for k in range(4)]
    L4 = np.load(q/'train_losses.npy')
    for k in range(4):
        print(f"  slot {k}: seed {m[k]['seed']}, holdout {qres['members'][k]['holdout_loss']:.6f}, "
              f"train loss last 2000 {qres['members'][k]['train_loss_last']:.5f}")
    for i, j in ((0, 2), (0, 1), (0, 3), (1, 3)):
        dist, mx = rel(m[i]['ema_state'], m[j]['ema_state'])
        same_loss = np.array_equal(L4[:, i], L4[:, j])
        print(f'  slot {i} vs {j}: EMA rel. distance {dist:.2e}, max |diff| {mx:.2e}, train losses bitwise equal {same_loss}')
    print('  initial weights: seed s gives torch.manual_seed(s); PointResidualCore(30, 512); identical by construction')
    d, mx = rel(p1['ema_state'], m[0]['ema_state'])
    a = np.load(q/'losses_holdout_000.npz')['ls'].astype(np.float64)
    b = np.load(pdir/'losses_holdout_000.npz')['ls'].astype(np.float64)
    dd, ee = common.paired(a, b)
    print(f'  K=4 slot 0 vs K=1 seed 0 (same draws, different batched kernels): EMA rel. distance {d:.2e}, '
          f'holdout diff {dd:+.2e} +- {ee:.1e}')
    b1 = np.load(q/'losses_holdout_001.npz')['ls'].astype(np.float64)
    b3 = np.load(q/'losses_holdout_003.npz')['ls'].astype(np.float64)
    for nm, bb in (('seed 1', b1), ('seed 2', b3)):
        dd, ee = common.paired(bb, a)
        print(f'  seed-to-seed scale: holdout {nm} - seed 0 = {dd:+.2e} +- {ee:.1e}')

    print('\n== K = 4 mixed-task pack (spiral s0, e2 uniform s1, e8 sphere4 s2, e6 exp s3)')
    x = C/'packed_k4_mixed_20k'
    xres = json.load(open(x/'result.json'))
    for r_ in xres['members']:
        print(f"  slot {r_['index']}: {r_['task']} seed {r_['seed']}: holdout {r_['holdout_loss']:.6f}, "
              f"train loss last 2000 {r_['train_loss_last']:.5f}")
    xm0 = sd(x/'model_000.pt')
    d, mx = rel(m[0]['ema_state'], xm0['ema_state'])
    LX = np.load(x/'train_losses.npy')
    print(f'  spiral seed 0 in the mixed pack vs slot 0 of the spiral pack: EMA rel. distance {d:.2e}, max |diff| {mx:.2e}, '
          f'train losses bitwise equal {np.array_equal(LX[:, 0], L4[:, 0])}')


if __name__ == '__main__':
    main()
