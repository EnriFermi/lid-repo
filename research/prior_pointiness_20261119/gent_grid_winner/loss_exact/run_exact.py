"""Exact posterior quantities for every draw of draws_<task>.npz (make_draws.py) and every noise source -> exact/<task>/<src>.npz.

Per draw (P = 256 held-out points x J = 16 draws, flattened point-major, row = i * 16 + j):
  vstar, sstar (30,)  exact velocity E[X - Z | Y = y] and exact score E[psi(Z) | Y = y] (normalised units; sstar absent for the ball)
  floor_v, floor_s    Rao-Blackwellised Bayes floor given y: tr Cov(X | y) / (1 - t)^2 and E[|psi(Z)|^2 | y] - |s*|^2 (sums over 30)
  err_v, err_s        deterministic quadrature: |fine - coarse|^2 of vstar / sstar (coarse = half the nodes; conservative)
  var_v, var_s        Monte Carlo (crescent, uniform): delta-method variance tr Var of the vstar / sstar estimates (0 for quadrature)
  level, ess, nodes   refinement level used (0, 1, 2), MC effective sample size, quadrature nodes (curves)
Refinement: quadrature draws with max(err_v / floor_v, err_s / floor_s) > 1e-4 are recomputed with twice (sphere4, gaussian4, exp)
or four times (curves) finer resolution, up to level 2; MC draws with ESS < 500 are recomputed with 8x (level 1) and 64x (level 2)
draws.  gaussian4 with the Gaussian source: closed form (the quadrature value is stored as vstar_quad / sstar_quad for the gate).
Re-runnable: existing exact/<task>/<src>.npz are skipped.
  python -B run_exact.py --task spiral [--sources b2_n3,b3_n5]
"""
import argparse
import time
import zlib

import numpy as np

import common as C
import post_curves as PC
import post_mc as PM
import post_quad as PQ

TOL = 1e-4
MC_N = dict(crescent=8192, uniform=2000)
CHUNK = dict(sphere4=512, gaussian4=256, exp=128, crescent=32, uniform=16)


def compute(task, src, yr, lam, level, rng, sp):
    """-> (fine moments, coarse moments or None, extra dict)."""
    if task == 'sphere4':
        n = 256*2**level
        return PQ.sphere4(src, yr, lam, n), PQ.sphere4(src, yr, lam, n//2), {}
    if task == 'gaussian4':
        if src.gaussian:
            return PQ.gaussian4_closed(yr, lam), PQ.gaussian4(src, yr, lam, 8), {}
        return PQ.gaussian4(src, yr, lam, 8*2**level), PQ.gaussian4(src, yr, lam, 4*2**level), {}
    if task == 'exp':
        n = (128*2**level, 96*2**level)
        return PQ.exp_task(src, yr, lam, n), PQ.exp_task(src, yr, lam, (n[0]//2, n[1]//2)), {}
    if task == 'spiral':
        f, c, nodes = PC.spiral(src, yr, lam, h=PC.H/4**level, cap=PC.SPIRAL_DTAU_CAP/4**level)
        return f, c, dict(nodes=nodes)
    if task == 'spaghetti':
        f, c, nodes = sp(src, yr, lam, h=PC.H/4**level, cap=2*np.pi/100_000/4**level, msub_max=2**(12+2*level))
        return f, c, dict(nodes=nodes)
    mom = PM.mc_moments(task, src, yr, lam, MC_N[task]*8**level, rng)
    return mom, None, dict(ess=mom['ess'], var_m=mom['var_m'], var_s=mom.get('var_s'))


def run_block(task, src, y, t, yr, lam, c, mean, level, rng, sp):
    a = C.SPAN[task]
    B = len(y)
    ch = max(1, CHUNK.get(task, B)//4**level) if task in CHUNK else B
    res = dict(vstar=np.zeros((B, 30)), sstar=np.zeros((B, 30)), floor_v=np.zeros(B), floor_s=np.zeros(B),
               err_v=np.zeros(B), err_s=np.zeros(B), var_v=np.zeros(B), var_s=np.zeros(B), ess=np.full(B, np.nan),
               nodes=np.zeros(B), vstar_quad=np.full((B, 30), np.nan), sstar_quad=np.full((B, 30), np.nan))
    for c0 in range(0, B, ch):
        sl = slice(c0, c0+ch)
        f, co, ex = compute(task, src, yr[sl], lam[sl], level, rng, sp)
        vs, ss, fv, fs = C.finalize(f, src, y[sl], t[sl], yr[sl], lam[sl], c, mean, a)
        res['vstar'][sl], res['floor_v'][sl] = vs, fv
        if ss is not None:
            res['sstar'][sl], res['floor_s'][sl] = ss, fs
        if co is not None:
            vc, sc, _, _ = C.finalize(co, src, y[sl], t[sl], yr[sl], lam[sl], c, mean, a)
            res['err_v'][sl] = ((vs-vc)**2).sum(1)
            if ss is not None:
                res['err_s'][sl] = ((ss-sc)**2).sum(1)
            if task == 'gaussian4' and src.gaussian:
                res['vstar_quad'][sl], res['sstar_quad'][sl] = vc, sc
                res['err_v'][sl] = 0.0; res['err_s'][sl] = 0.0
        if 'nodes' in ex:
            res['nodes'][sl] = ex['nodes']
        if 'ess' in ex:
            res['ess'][sl] = ex['ess']
            res['var_v'][sl] = ex['var_m']/c**2/(1-t[sl])**2
            if ex['var_s'] is not None:
                res['var_s'][sl] = ex['var_s']
    return res


def main():
    p = argparse.ArgumentParser(); p.add_argument('--task', required=True, choices=list(C.KEY))
    p.add_argument('--sources', default=''); a = p.parse_args()
    task = a.task
    dr = C.load_draws(task)
    srcs = a.sources.split(',') if a.sources else list(dr['sources'])
    out_dir = C.HERE/'exact'/task; out_dir.mkdir(parents=True, exist_ok=True)
    sp = PC.Spaghetti() if task == 'spaghetti' else None
    c, mean = float(dr['scale']), dr['mean'].astype(np.float64)
    for tag in srcs:
        out = out_dir/f'{tag}.npz'
        if out.exists():
            continue
        t0 = time.time()
        src = C.Src(tag); si = list(dr['sources']).index(tag)
        y, t, yr, lam = C.raw_inputs(dr, si)
        y, t, yr, lam = y.reshape(-1, 30), t.ravel(), yr.reshape(-1, 30), lam.ravel()
        rng = np.random.default_rng(zlib.crc32(f'{task}/{tag}'.encode()))
        res = run_block(task, src, y, t, yr, lam, c, mean, 0, rng, sp)
        level = np.zeros(len(y), dtype=np.int8)
        for lev in (1, 2):
            if task in PM.DIM:
                bad = np.nonzero(res['ess'] < 500)[0]
            else:
                rel = np.maximum(res['err_v']/np.maximum(res['floor_v'], 1e-300),
                                 res['err_s']/np.maximum(res['floor_s'], 1e-300) if src.has_score else 0)
                bad = np.nonzero(rel > TOL)[0]
            if len(bad) == 0:
                break
            r2 = run_block(task, src, y[bad], t[bad], yr[bad], lam[bad], c, mean, lev, rng, sp)
            for k in res:
                res[k][bad] = r2[k]
            level[bad] = lev
        if not src.has_score:
            for k in ('sstar', 'floor_s', 'err_s', 'var_s', 'sstar_quad'):
                res.pop(k)
        assert np.isfinite(res['vstar']).all() and np.isfinite(res['floor_v']).all(), tag
        np.savez_compressed(out, level=level, **res)
        rv = res['err_v']/np.maximum(res['floor_v'], 1e-300)
        msg = (f'{task} {tag}: {time.time()-t0:.0f}s  levels {np.bincount(level, minlength=3).tolist()}  '
               f'max err_v/floor {rv.max():.1e}  mean floor_v/30 {res["floor_v"].mean()/30:.4f}')
        if task in PM.DIM:
            msg += f'  min ESS {np.nanmin(res["ess"]):.0f}  max var_v/floor {np.max(res["var_v"]/res["floor_v"]):.1e}'
        print(msg, flush=True)


if __name__ == '__main__':
    main()
