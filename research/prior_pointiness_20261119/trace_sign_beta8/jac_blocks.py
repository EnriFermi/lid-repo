"""Test (b): split the model's Jacobian trace at clean points into the data-span block and the off-span block.

Every task's data lie in a coordinate subspace S (raw coefficients; the coordinates where some trace point is nonzero;
the checkpoint mean is exactly 0 outside S, so S is the same in normalised units).  E[X_i | Y = y] = 0 for i outside S at
every y and lambda, so the exact off-span block of d E[X | Y = y] / dy is 0 and the exact trace T* sits in the span block.
For flat tasks (gaussian4: S = R^5 = tangent space; crescent, uniform) the span block is the tangent block and the off-span
block is the whole normal block.

Random variables: x = one of the 256 trace points (weight 1/256), lambda = one of the first 4 protocol scales.
  model: J(x, lambda) = d q / d y at y = x (jaclib.jac_q; full 30 x 30, autograd through the velocity core)
  T_span = sum_{i in S} J_ii,  T_off = sum_{i not in S} J_ii,  T_model = T_span + T_off
  exact: T*(x, lambda) from gent_grid_winner/trace_exact/<task>.npz
Gate: T_model = common_response of test_scale_curves.npz (max abs diff per model, all 256 x 4 cells).

  python -B jac_blocks.py [--tasks gaussian4,...]  -> jac_blocks.json (per model, per lambda: means over points)
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import jaclib as J

HERE = Path(__file__).resolve().parent
BETAS = ['2', '3', '4', '8']
NUS = ['2.5', '3', '5', '10', '30', 'inf']
NLAM = 4


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tasks', default='gaussian4,crescent,uniform,exp,sphere4,spiral,spaghetti')
    p.add_argument('--threads', type=int, default=16)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    out_f = HERE/'jac_blocks.json'
    out = json.loads(out_f.read_text()) if out_f.exists() else {}
    for task in a.tasks.split(','):
        x = J.points(task)
        span = np.flatnonzero(np.abs(x).max(0) > 0)
        off = np.setdiff1d(np.arange(J.D), span)
        z = np.load(J.GRID/'trace_exact'/f'{task}.npz')
        srcs = [str(s) for s in z['sources']]
        res = out.get(task, {})
        res['span'] = span.tolist()
        t0 = time.time()
        for b in BETAS:
            for n in NUS:
                src = f'b{b}_n{n}'
                Tstar = z['T'][srcs.index(src)][:, :NLAM]
                for s in range(3):
                    key = f'{src}/seed{s}'
                    if key in res:
                        continue
                    m, mean, scale = J.load(src, s, task)
                    assert np.abs(mean[off]).max() == 0
                    y = (x-mean)/scale
                    c = np.load(J.GRID/'runs'/src/f'seed{s}'/J.TASK_DIR[task]/'test_scale_curves.npz')
                    lam = c['common_scales'][:NLAM]
                    rows, gate = [], 0.
                    for k in range(NLAM):
                        Jq = J.jac_q(m, y, lam[k])
                        dg = np.diagonal(Jq, axis1=1, axis2=2)
                        tot, ts, to = dg.sum(1), dg[:, span].sum(1), dg[:, off].sum(1)
                        gate = max(gate, float(np.abs(tot-c['common_response'][:256, k]).max()))
                        fin = np.isfinite(Tstar[:, k])
                        rows.append(dict(lam=float(lam[k]), T_model=float(tot.mean()), T_span=float(ts.mean()),
                                         T_off=float(to.mean()), T_exact=float(np.nanmean(Tstar[:, k])),
                                         span_err=float((ts[fin]-Tstar[fin, k]).mean()),
                                         off_sd_points=float(to.std()), span_err_sd_points=float((ts[fin]-Tstar[fin, k]).std())))
                    res[key] = dict(rows=rows, gate_max_abs=gate)
                print(f'{task} {src} {time.time()-t0:.0f}s', flush=True)
        out[task] = res
        out_f.write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
