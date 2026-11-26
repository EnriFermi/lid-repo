"""Verification gates for loss_table.json (heldout_loss.py) before plotting.

(0) trace_log_reproduced vs the logged trace value (same draws, same points, same weights): float-rounding agreement
    for every model.
(a) Gaussian cells (beta 2, nu inf): our velocity loss vs the trace log's velocity loss (EMA, step 70000, 64 other
    Gaussian draws per point). z = difference / (sqrt(2) * our standard error over points); sqrt(2) assumes the
    trace value has the same standard error; conservative, since the point-to-point part is shared and cancels.
(b) velocity + score vs the receipt's native_validation_loss (one draw per point, sum of both heads) and each head vs
    the mean training loss of the last 5000 steps (raw weights, training batches): ratios per source.
"""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
rows = json.loads((HERE/'loss_table.json').read_text())
print(len(rows), 'models')

rel = np.array([abs(r['trace_log_reproduced']/r['trace_log_gaussian_fm_loss_ema70k']-1) for r in rows])
print(f'(0) reproduced trace value: max relative difference {rel.max():.2e}, median {np.median(rel):.2e}')

g = [r for r in rows if r['beta'] == '2' and r['nu'] == 'inf']
z = np.array([(r['velocity']-r['trace_log_gaussian_fm_loss_ema70k'])/(np.sqrt(2)*r['velocity_se']) for r in g])
d = np.array([r['velocity']/r['trace_log_gaussian_fm_loss_ema70k']-1 for r in g])
print(f'(a) Gaussian cells n={len(g)}: |z| max {np.abs(z).max():.2f}, mean z {z.mean():+.2f}, '
      f'relative difference mean {d.mean():+.4f} range [{d.min():+.4f}, {d.max():+.4f}]; '
      f'our se/loss median {np.median([r["velocity_se"]/r["velocity"] for r in g]):.4f}')
for r, zz in zip(g, z):
    print(f'    {r["task"]:28s} seed {r["seed"]}  ours {r["velocity"]:.4f} ± {r["velocity_se"]:.4f}  '
          f'trace {r["trace_log_gaussian_fm_loss_ema70k"]:.4f}  z {zz:+.2f}')

print('(b) per source: median [min, max] of the ratios')
by = defaultdict(list)
for r in rows:
    by[(r['beta'], r['nu'])].append(r)
fmt = lambda a: f'{np.median(a):.3f} [{np.min(a):.3f}, {np.max(a):.3f}]'
allv, alls, alln = [], [], []
for key in sorted(by, key=lambda k: (float(k[0]), float(k[1]))):
    rs = by[key]
    tv = [r['velocity']/r['train_velocity_last5k'] for r in rs]; allv += tv
    line = f'    b{key[0]:>3} n{key[1]:>3}: velocity / train_last5k {fmt(tv)}'
    if rs[0]['score'] is not None:
        ts = [r['score']/r['train_score_last5k'] for r in rs]; alls += ts
        nv = [(r['velocity']+r['score'])/r['native_validation_loss'] for r in rs]; alln += nv
        line += f'   score / train_last5k {fmt(ts)}   (velocity+score) / native_validation {fmt(nv)}'
    else:
        nv = [r['velocity']/r['native_validation_loss'] for r in rs]; alln += nv
        line += f'   velocity / native_validation {fmt(nv)}'
    print(line)
print(f'    all: velocity/train {fmt(allv)}  score/train {fmt(alls)}  total/native_validation {fmt(alln)}')
