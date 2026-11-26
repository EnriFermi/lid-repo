"""Arrows beta x nu generalized-t grid on one GPU: sequential models, resumable, with the LID readout per model.

Jobs (seed-major): seeds 0..2 x sources (beta in 2,3,4,8) x (nu in 2.5,3,5,10,30,inf) + the ball (beta = nu = inf)
= 75 models. Each job: train with the recipe in --recipe (train.py, CUDA-graph path), then
  * holdout curves: the 1000 source-train holdout images, 29 protocol scales, Full and Response (Hutchinson, P probes);
    lambda selection = argmin holdout MAE of the primary readout (Full; Response for the ball), ties -> smaller lambda;
  * test curves: the first --n-test images of the test split, same scales and readouts (Response reuses the Full index);
  * held-out loss per head at fixed t on val[:2000]; 64 samples (Heun, 100 steps).
Writes <out>/<rel>/{model.pt, train.json, losses.npy, curves.npz, result.json, samples.npy} and <rel>/DONE last.
A restart skips every job with DONE. <out>/status.json: done, remaining, mean seconds per model, ETA (UTC).

  python -u -B grid.py --recipe recipe_winner.json --out grid_runs [--only 0] [--steps N] [--n-test 2000]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import common as C
import train as TR

BETAS = ['2', '3', '4', '8']
NUS = ['2.5', '3', '5', '10', '30', 'inf']


def jobs(seeds):
    out = []
    for s in seeds:
        for b in BETAS:
            for n in NUS:
                out.append(dict(seed=s, beta=b, nu=n, rel=f'b{b}_n{n}/seed{s}'))
        out.append(dict(seed=s, beta='inf', nu='inf', rel=f'binf_ninf/seed{s}'))
    return out


def per_k(pred, target):
    return {int(k): float(np.abs(pred[target == 6*k]-6*k).mean()) for k in range(1, 5)}


def readout_eval(model, data, test_x, test_y, ball, probes, out, job):
    model.eval(); model = model.float().to(memory_format=torch.contiguous_format)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    lam = C.protocol_scales()
    t0 = time.time()
    if ball:
        Rh = C.curves_response(model, data['holdout'], lam, probes); Fh = None
    else:
        Fh, Rh = C.curves(model, data['holdout'], lam, probes)
    yh = data['holdout_lid']
    k, mae_h = C.select(Rh if ball else Fh, yh)
    t1 = time.time()
    if ball:
        Rt = C.curves_response(model, test_x, lam, probes, seed=1); Ft = None
    else:
        Ft, Rt = C.curves(model, test_x, lam, probes, seed=1)
    t2 = time.time()
    loss = C.heldout_loss(model, data['val'], ball=ball, beta=job['beta'], nu=job['nu'])
    smp = C.sample(model, 64, steps=100, seed=0)
    np.save(out/'samples.npy', np.clip(C.to_raw(smp), 0, 255).astype(np.uint8))
    t3 = time.time()
    arrays = dict(scales=lam, holdout_response=Rh, holdout_target=yh, test_response=Rt, test_target=test_y)
    if not ball:
        arrays.update(holdout_full=Fh, test_full=Ft)
    np.savez_compressed(out/'curves.npz', **arrays)
    res = dict(selected_index=k, selected_lambda=float(lam[k]), primary='response' if ball else 'full',
               holdout_primary_mae=float(mae_h[k]), holdout_primary_mae_curve=mae_h.tolist(),
               test_response_mae=float(np.abs(Rt[:, k]-test_y).mean()), test_response_mae_per_k=per_k(Rt[:, k], test_y),
               test_full_mae=None if ball else float(np.abs(Ft[:, k]-test_y).mean()),
               test_full_mae_per_k=None if ball else per_k(Ft[:, k], test_y),
               test_response_mae_curve=np.abs(Rt-test_y[:, None]).mean(0).tolist(),
               test_full_mae_curve=None if ball else np.abs(Ft-test_y[:, None]).mean(0).tolist(),
               heldout_loss=loss, probes=probes, n_holdout=len(yh), n_test=len(test_y),
               eval_seconds=dict(holdout=t1-t0, test=t2-t1, loss_samples=t3-t2))
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--recipe', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seeds', default='0,1,2'); p.add_argument('--only', type=int, nargs='*')
    p.add_argument('--steps', type=int, help='override the recipe steps (smoke test)')
    p.add_argument('--n-test', type=int, default=2000); p.add_argument('--probes', type=int, default=16)
    p.add_argument('--sources', help='comma list b:n to restrict (smoke test)')
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    recipe = json.loads(a.recipe.read_text())
    (a.out/'recipe.json').write_text(json.dumps(recipe, indent=1))
    all_jobs = jobs([int(s) for s in a.seeds.split(',')])
    if a.sources:
        keep = set(a.sources.split(','))
        all_jobs = [j for j in all_jobs if f"{j['beta']}:{j['nu']}" in keep]
    if a.only is not None:
        all_jobs = [all_jobs[i] for i in a.only]
    import torch._dynamo
    torch._dynamo.config.cache_size_limit = 256          # one compiled entry per model instance is fine
    torch._dynamo.config.accumulated_cache_size_limit = 4096
    data = C.datasets('cuda')
    traw, tlid = C.load_split('test')
    test_x = C.to_model(traw[:a.n_test]); test_y = tlid[:a.n_test].astype(np.float64)
    status_path = a.out/'status.json'
    times = []

    def status(cur=None):
        done = [j['rel'] for j in all_jobs if (a.out/j['rel']/'DONE').exists()]
        failed = [j['rel'] for j in all_jobs if (a.out/j['rel']/'FAILED').exists()]
        rem = len(all_jobs)-len(done)
        mean = float(np.mean(times)) if times else recipe.get('expected_seconds_per_model', float('nan'))
        eta = dt.datetime.utcnow()+dt.timedelta(seconds=rem*mean) if math.isfinite(mean) else None
        status_path.write_text(json.dumps(dict(
            done=len(done), remaining=rem, total=len(all_jobs), failed=failed, current=cur,
            mean_seconds_per_model_this_session=mean, eta_utc=eta.isoformat(timespec='minutes')+'Z' if eta else None,
            updated_utc=dt.datetime.utcnow().isoformat(timespec='seconds')+'Z'), indent=1))
    status()
    for j in all_jobs:
        d = a.out/j['rel']
        if (d/'DONE').exists():
            continue
        d.mkdir(parents=True, exist_ok=True)
        status(j['rel'])
        t0 = time.time()
        try:
            args = SimpleNamespace(**{**TR.DEFAULTS, **recipe['train'], 'name': '.', 'out': str(d), 'seed': j['seed'],
                                      'beta': j['beta'], 'nu': j['nu'], 'graph': True, 'log_every': 2000})
            if a.steps:
                args.steps = a.steps
            model, info, _ = TR.train(args, data=data)
            res = readout_eval(model, data, test_x, test_y, j['beta'] == 'inf', a.probes, d, j)
            res.update(job=j, train=info, seconds_total=time.time()-t0)
            (d/'result.json').write_text(json.dumps(res, indent=1, default=float))
            (d/'DONE').write_text(dt.datetime.utcnow().isoformat()+'Z\n')
            del model
            import gc; gc.collect(); torch.cuda.empty_cache()
            times.append(time.time()-t0)
            print(f"[{dt.datetime.utcnow():%H:%M}] {j['rel']} done in {time.time()-t0:.0f}s  lambda* "
                  f"{res['selected_lambda']:.3g}  test Full {res['test_full_mae']}  Resp {res['test_response_mae']:.3f}",
                  flush=True)
        except Exception:
            (d/'FAILED').write_text(traceback.format_exc())
            print(f"{j['rel']} FAILED\n{traceback.format_exc()}", flush=True)
            torch.cuda.empty_cache()
        status()
    status()
    print('grid finished', flush=True)


if __name__ == '__main__':
    main()
