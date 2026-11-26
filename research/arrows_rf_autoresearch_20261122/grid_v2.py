"""Arrows beta x nu grid, version 2 (2026-11-22): the analytic part of every cell is the posterior under the fit-only
pixel prior for THAT cell's noise law (gent_posterior.py via model_gp.TwoHeadGP, precond 'pixel_gent'); for beta = 2,
nu = inf it equals the old part bit for bit (g0.json). Differences from grid.py (whose readout and loss code is reused):
  * arch = recipe arch with precond 'pixel_gent' and src = [beta, nu];
  * the 64 samples start from Y_0 = Z ~ the cell's own noise law (grid.py / common.sample drew Gaussian Z in every cell);
  * result.json also stores s_d per k (d = 6k, D = 3072) so that lambda selection in lambda * s_d can be redone.
Jobs, order (seed-major: all 25 sources of seed 0 first), readout (29 protocol scales, holdout + first n_test test
images, Full and Response, 16 probes), held-out loss and resumability (DONE files) are as in grid.py.

  python -u -B grid_v2.py --recipe recipe_grid_v2.json --out grid_runs_v2 [--steps N] [--sources 8:inf,inf:inf]
"""
from __future__ import annotations

import argparse
import datetime as dt
import gc
import json
import math
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import common as C
import grid as G
import model_gp as MG
import train as TR

MG.patch()
C.frozen_path()
from safe_noise import safe_gent_noise  # noqa: E402


def s_d(beta, nu, d, D=3072):
    """s_d^2 = h(d)/h(D), h(j) = M(j+1)/(j M(j-1)), M(j) = int_0^inf r^j k(r) dr: coordinate variance of the cell's radial
    profile used as a d-dimensional law, relative to D dimensions (Gaussian 1, ball (D+2)/(d+2))."""
    beta, nu = float(beta), float(nu)
    if beta == 2 and math.isinf(nu):
        return 1.0
    if math.isinf(beta):
        return math.sqrt((D+2)/(d+2))
    if beta == 2:                         # Student: closed form (the heavy tail makes quadrature slow to converge)
        return math.sqrt((nu-2)/(nu+D-d-2))
    u = np.linspace(-12, 400, 1_000_001)  # tail of M(D+1) decays like exp((2 - nu) u) for finite nu
    with np.errstate(over='ignore'):
        logk = -np.exp(beta*u)/beta if math.isinf(nu) else -(nu+D)/beta*np.logaddexp(0, beta*u-math.log(nu))

    def M(j):
        lw = (j+1)*u+logk; m = lw.max()
        return m+np.log(np.trapezoid(np.exp(lw-m), u))
    h = lambda j: np.exp(M(j+1)-M(j-1))/j  # noqa: E731
    return float(np.sqrt(h(d)/h(D)))


@torch.no_grad()
def sample_src(model, n, beta, nu, steps=100, seed=0):
    """Heun ODE from Y_0 = Z ~ the cell's noise law (unit coordinate variance) at t = 0 to t = 1."""
    g = torch.Generator(device='cuda'); g.manual_seed(seed)
    b_, n_ = (math.inf if beta == 'inf' else float(beta)), (math.inf if nu == 'inf' else float(nu))
    z = torch.randn((n, 3072), device='cuda', generator=g)
    y = (z if (b_ == 2 and math.isinf(n_)) else safe_gent_noise(z, b_, n_, g)).view(n, 3, 32, 32)
    ts = torch.linspace(0., 1., steps+1, device='cuda')
    for i in range(steps):
        t0, t1 = ts[i].clamp(min=C.TIME_MIN), ts[i+1]
        h = float(t1-ts[i])
        v0 = model.v(y, t0.expand(n))
        if i < steps-1:
            y = y+h*0.5*(v0+model.v(y+h*v0, t1.expand(n)))
        else:
            y = y+h*v0
    return y


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--recipe', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seeds', default='0,1,2'); p.add_argument('--steps', type=int, help='override (smoke test)')
    p.add_argument('--n-test', type=int, default=2000); p.add_argument('--probes', type=int, default=16)
    p.add_argument('--sources', help='comma list b:n to restrict (smoke test)')
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    recipe = json.loads(a.recipe.read_text())
    (a.out/'recipe.json').write_text(json.dumps(recipe, indent=1))
    all_jobs = G.jobs([int(s) for s in a.seeds.split(',')])
    if a.sources:
        keep = set(a.sources.split(','))
        all_jobs = [j for j in all_jobs if f"{j['beta']}:{j['nu']}" in keep]
    import torch._dynamo
    torch._dynamo.config.cache_size_limit = 256
    torch._dynamo.config.accumulated_cache_size_limit = 4096
    data = C.datasets('cuda')
    traw, tlid = C.load_split('test')
    test_x = C.to_model(traw[:a.n_test]); test_y = tlid[:a.n_test].astype(np.float64)
    C.sample = None                       # guard: grid.readout_eval's Gaussian-source sampler must not be used
    times = []
    base_arch = json.loads(recipe['train']['arch'])

    def status(cur=None):
        done = [j['rel'] for j in all_jobs if (a.out/j['rel']/'DONE').exists()]
        failed = [j['rel'] for j in all_jobs if (a.out/j['rel']/'FAILED').exists()]
        rem = len(all_jobs)-len(done)
        mean = float(np.mean(times)) if times else recipe.get('expected_seconds_per_model', float('nan'))
        eta = dt.datetime.utcnow()+dt.timedelta(seconds=rem*mean) if math.isfinite(mean) else None
        (a.out/'status.json').write_text(json.dumps(dict(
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
            arch = {**base_arch, 'precond': 'pixel_gent', 'src': [j['beta'], j['nu']]}
            args = SimpleNamespace(**{**TR.DEFAULTS, **recipe['train'], 'arch': json.dumps(arch), 'name': '.',
                                      'out': str(d), 'seed': j['seed'], 'beta': j['beta'], 'nu': j['nu'],
                                      'graph': True, 'log_every': 2000})
            if a.steps:
                args.steps = a.steps
            model, info, _ = TR.train(args, data=data)
            smp_holder = {}

            def sampler(m, n, steps=100, seed=0):
                smp_holder['y'] = sample_src(m, n, j['beta'], j['nu'], steps=steps, seed=seed)
                return smp_holder['y']
            C.sample = sampler
            res = G.readout_eval(model, data, test_x, test_y, j['beta'] == 'inf', a.probes, d, j)
            C.sample = None
            raw = C.to_raw(smp_holder['y'])
            cnt = C.count_arrows(raw)
            res['samples'] = dict(source='own noise law', n=len(cnt), finite=bool(np.isfinite(raw).all()),
                                  count_hist=np.bincount(np.clip(cnt, 0, 8), minlength=9).tolist(),
                                  empty_frac=float((cnt == 0).mean()), mean_count=float(cnt.mean()))
            res['s_d'] = {int(k): s_d(j['beta'], j['nu'], 6*k) for k in range(1, 5)}
            res['s_d_definition'] = 's_d^2 = h(d)/h(D), h(j) = M(j+1)/(j M(j-1)), M(j) = int r^j k(r) dr, d = 6k, D = 3072'
            res['analytic_part'] = 'gent_posterior.analytic (pixel prior posterior for the cell noise law)'
            res.update(job=j, train=info, seconds_total=time.time()-t0)
            (d/'result.json').write_text(json.dumps(res, indent=1, default=float))
            (d/'DONE').write_text(dt.datetime.utcnow().isoformat()+'Z\n')
            del model
            gc.collect(); torch.cuda.empty_cache()
            times.append(time.time()-t0)
            print(f"[{dt.datetime.utcnow():%H:%M}] {j['rel']} done in {time.time()-t0:.0f}s (train {info['train_seconds']:.0f}"
                  f" + compile {info['compile_seconds']:.0f}, eval {sum(res['eval_seconds'].values()):.0f})  lambda* "
                  f"{res['selected_lambda']:.3g}  test Full {res['test_full_mae']}  Resp {res['test_response_mae']:.3f}"
                  f"  empty {res['samples']['empty_frac']:.2f}", flush=True)
        except Exception:
            C.sample = None
            (d/'FAILED').write_text(traceback.format_exc())
            print(f"{j['rel']} FAILED\n{traceback.format_exc()}", flush=True)
            torch.cuda.empty_cache()
        status()
    status()
    print('grid finished', flush=True)


if __name__ == '__main__':
    main()
