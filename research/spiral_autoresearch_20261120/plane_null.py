"""Split the holdout loss of a model into the 2 spiral-plane coordinates and the 28 coordinates that are exactly 0 in
the data (there the target -z is a deterministic function of x_t, so the best possible loss is 0), per t-range.
Also prints the reference 2/(30 t^2) (best possible loss if the posterior of x given x_t were a 2-D isotropic Gaussian
of variance ((1-t)/t)^2 per plane coordinate) and 1/(30 t^2) (1-D, posterior spread along the curve only).
CPU only; same fixed draws as common.evaluate.

  .venv/bin/python -B paper/notes/spiral_autoresearch_20261120/plane_null.py run [run ...]
"""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import train as tr  # noqa: E402

torch.set_num_threads(8)
c = common.load_cell()
x = torch.tensor(c['holdout'], dtype=torch.float32)
t, z = common.eval_draws(1000, 30, device='cpu')
BINS = [(0.001, 0.05), (0.05, 0.9), (0.9, 0.99), (0.99, 0.999), (0.999, 1.01)]
for name in sys.argv[1:]:
    ck = torch.load(tr.RUNS/name/'model.pt', map_location='cpu', weights_only=False)
    m = tr.build(argparse.Namespace(**ck['args']), 30); m.load_state_dict(ck['ema_state']); m.eval()
    print(name)
    for lo, hi in BINS:
        msk = (t >= lo) & (t < hi); kk, nn = torch.nonzero(msk, as_tuple=True)
        tt = t[kk, nn]; zz = z[kk, nn]; xx = x[nn]
        with torch.no_grad():
            e = (m(tt[:, None]*xx + (1 - tt)[:, None]*zz, 999*tt) - (xx - zz))**2
        ref2 = (2/(30*tt**2)).mean(); ref1 = (1/(30*tt**2)).mean()
        print(f'  t in [{lo}, {hi}): n = {len(tt):6d}  total {e.mean():.4f}  plane part {e[:, :2].sum(1).mean()/30:.4f}  '
              f'null part {e[:, 2:].sum(1).mean()/30:.5f}   (2/(30t^2) = {ref2:.4f}, 1/(30t^2) = {ref1:.4f})')
