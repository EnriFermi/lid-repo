"""Training throughput: canonical train_model (one model) vs train_packed (K models), same GPU window.

Synthetic D = 30 data (fit 99000, holdout 1000 as in the coefficient cells), the benchmark rectified-flow
config, `--steps` steps with validation every 500 (canonical cadence, so validation cost is included).
Prints model-steps per second; trainings per GPU-hour = 3600 * rate / 128000.

  /home/coder/project/lid-repo/.venv/bin/python bench_throughput.py --code-root <worktree> \
      --mode pack --variant gent --k 147 --groups 21 --steps 1500
"""
import argparse
import dataclasses
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import torch

GRID = [(b, n) for b in ('2', '3', '4', '8') for n in ('3', '5', '10', '30', 'inf')] + [('inf', 'inf')]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--code-root', type=Path, required=True)
    p.add_argument('--mode', choices=['single', 'pack'], required=True)
    p.add_argument('--variant', choices=['rf', 'gent'], required=True)
    p.add_argument('--k', type=int, default=1); p.add_argument('--groups', type=int, default=1)
    p.add_argument('--steps', type=int, default=1500)
    a = p.parse_args()
    sys.path.insert(0, str(a.code_root.resolve()))
    from experiments.fair_protocol import geometry, resolve
    from models import training
    from models.packed_training import PackJob, train_packed
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    rng = np.random.default_rng(0)
    fit = (rng.normal(size=(99_000, 30))*np.r_[np.ones(5), 1e-2*np.ones(25)]).astype(np.float32)
    holdout = fit[:1000].copy()
    base, _ = resolve('rectified_flow', geometry('toy', 'coefficients', (30,)), rank=30, device='cuda',
                      steps=a.steps, preflight=True)
    base = dataclasses.replace(base, terminal_decay_steps=a.steps//4, ema_start_step=a.steps-a.steps//4,
                               validation_interval_steps=500)

    def cfg(k):
        extra = dict(seed=k)
        if a.variant == 'gent':
            beta, nu = GRID[k % a.groups]
            extra.update(native_variant='gent_flowmatching', gent_beta=beta, gent_nu=nu)
        return dataclasses.replace(base, **extra)

    with tempfile.TemporaryDirectory() as d:
        torch.cuda.synchronize(); start = time.time()
        if a.mode == 'single':
            training.train_model('rectified_flow', fit, holdout, cfg(0), Path(d)/'m.pt')
            k = 1
        else:
            jobs = [PackJob('rectified_flow', fit, holdout, dataclasses.replace(cfg(i), training_execution='vmap_pack_v1'),
                            Path(d)/f'm{i}.pt') for i in range(a.k)]
            train_packed(jobs, pack_seed=0)
            k = a.k
        torch.cuda.synchronize(); seconds = time.time()-start
    rate = k*a.steps/seconds
    print(json.dumps(dict(mode=a.mode, variant=a.variant, k=k, groups=a.groups, steps=a.steps,
                          seconds=round(seconds, 1), model_steps_per_s=round(rate, 1),
                          trainings_per_gpu_hour=round(3600*rate/128000, 2),
                          peak_gib=round(torch.cuda.max_memory_allocated()/2**30, 2))), flush=True)


if __name__ == '__main__':
    main()
