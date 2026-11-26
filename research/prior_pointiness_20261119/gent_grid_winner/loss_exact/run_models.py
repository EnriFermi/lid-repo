"""Model outputs on the common-random-number draws (make_draws.py) -> model_out/<src>/<seed>/<task>.npz (float32).

For every complete model of the winner grid (runs/*/seed*/*/complete.json; EMA weights at step 70,000, loaded with
models.training.load_checkpoint exactly as heldout_loss.py): velocity head model(y, 999 t) and, except for the ball, the
kernel-score head model.kernel_score_output(y, 999 t), on the 256 x 16 draws of the model's own noise source, FP32 with
TF32 off, one forward pass of 4096 rows per head.  The checkpoint normalisation is asserted equal to the one used for
the draws.  Re-runnable: existing outputs are skipped (new nu = 2.5 models are added on the next run).
  python -B run_models.py [--device cuda]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

import common as C

sys.path.insert(0, str(C.CODE))
from models import training   # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False


def main():
    p = argparse.ArgumentParser(); p.add_argument('--device', default='cuda'); a = p.parse_args()
    dev = a.device
    draws = {}
    done = 0
    for cfile in sorted((C.GRID/'runs').glob('*/seed*/*/complete.json')):
        run = cfile.parent
        src, seed, task_dir = run.relative_to(C.GRID/'runs').parts
        task = C.SHORT[task_dir]
        out = C.HERE/'model_out'/src/seed/f'{task}.npz'
        if out.exists():
            continue
        if task not in draws:
            draws[task] = C.load_draws(task)
        dr = draws[task]
        si = list(dr['sources']).index(src)
        res = training.load_checkpoint(run/'model.pt', device=dev)
        model = res.model.eval()
        assert np.array_equal(np.asarray(res.normalization_mean, dtype=np.float64).ravel(), dr['mean'].ravel()), run
        assert float(res.normalization_scale) == float(dr['scale']), run
        y = torch.as_tensor(dr['y'][si].reshape(-1, 30), dtype=torch.float32, device=dev)
        t = torch.as_tensor(dr['t'].reshape(-1), dtype=torch.float32, device=dev)
        with torch.no_grad():
            mv = model(y, 999*t).float().cpu().numpy()
            ms = model.kernel_score_output(y, 999*t).float().cpu().numpy() if src != 'binf_ninf' else None
        out.parent.mkdir(parents=True, exist_ok=True)
        if ms is None:
            np.savez_compressed(out, velocity=mv)
        else:
            np.savez_compressed(out, velocity=mv, score=ms)
        assert np.isfinite(mv).all() and (ms is None or np.isfinite(ms).all()), run
        done += 1
        if done % 50 == 0:
            print(done, run, flush=True)
        del model, res
    print('new model outputs:', done)


if __name__ == '__main__':
    main()
