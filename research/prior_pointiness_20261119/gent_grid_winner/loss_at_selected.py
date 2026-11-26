"""Held-out FM losses and the unlearned fraction AT THE TIME t* = 1/(1 + lambda*) OF THE LAMBDA EACH MODEL SELECTED.

lambda -> t (verified in the frozen worktree): models.native_tasks.predict normalises the query with the checkpoint
mean / scale and passes lambda unchanged; models.native_gent.NativeGenTFlow.canonical_posterior makes lambda a float32
tensor, t = 1/(1 + lambda) in float32 and calls the velocity core at (t x, 999 t).  Training draws Y_t = t X + (1 - t) Z
in the same normalised units, so Y_t / t = X + lambda Z with lambda = (1 - t)/t.  at_selected_common.protocol_t
reproduces the float32 arithmetic; the condition is float32(999 t*).

Random variables (normalised units).  X ~ uniform on the task's 1000 held-out source-train points (holdout_curve.npz
query_ids; identical for all models of a task, asserted), Z ~ the model's own noise source (unit coordinate variance),
independent of X; fixed t = t*; Y = t* X + (1 - t*) Z (float32, the expression of heldout_loss.py).  Draws: exactly the
Z draws of heldout_loss.py (per source: CUDA generator 20261121 for the (now unused) t and the N(0, I_30) draw, CUDA
generator 20261122 for the radius; 4 chunks of 16 draws for all 1000 points, draw j of point i = row j*1000 + i), with
t replaced by t*.  So every model of a source sees the same Z, and only t differs between the selected lambdas.
Per draw and head (velocity: target T = X - Z, exact e = v*(Y) = E[X - Z | Y]; score: T = psi(Z), e = s*(Y) = E[psi(Z) | Y];
expectations over X ~ population posterior given Y, for the model's own source; m = model output; sums over the 30
coordinates divided by 30):
  L = |m - T|^2/30,  exc = |m - e|^2/30,  LstarD = |T - e|^2/30,  cross = (T - e).(e - m)/30   (L = LstarD + exc + 2 cross)
  Lstar_rb = E[|T - e|^2 | Y]/30 (closed-form conditional floor),  L0d = |T - mean T|^2/30 (best constant on the same draws)
  U(t*) = mean exc / (mean L0d - mean LstarD)        (0 = exact conditional mean, 1 = no better than a constant)
Monte Carlo posteriors (crescent, uniform) are de-biased with their delta-method variance V (exc - V, LstarD - V, cross + V).
Raw losses L_raw (heatmaps) use all 64 draws x 1000 points; U uses the first K draws per point (K adaptive, see below).
Standard errors.  se_Z: Monte Carlo error over the Z draws GIVEN the 1000 points (the estimand averages exactly over the
1000 points): se^2 = sum_i Var_j(influence_ij) / (K N^2), influence of draw j of point i for a ratio A/B:
(a_ij - U b_ij)/mean b.  se_pop: cluster SE over the 1000 points (std of per-point means / sqrt(N)), i.e. also counting the
choice of the 1000 points from the data law.  K: start with 2 draws per point; while se_Z(U) > 10% of U for any model or
head of a (task, source, lambda*) combination, double K (max 16 = the first chunk of heldout_loss.py).

Stages:
  --stage draws   (GPU)  x per task, Z per source, Y per (task, source, selected index) for the first 16 draws,
                         model outputs of every model at each of its selected t* (all 64 draws: per-draw raw losses;
                         first 16 draws: outputs stored) -> at_selected/
  --stage exact   (CPU)  exact posteriors for the requested draw blocks (at_selected/k_request.json; default K = 2),
                         one process per worker, file-lock work queue:  --workers 8
  --stage report         per model and rule -> at_selected_table.json (loss_* fields), gates, k_request.json update,
                         heatmaps (heatmap_loss_at_selected_*, heatmap_unlearned_at_selected_*)
  --stage gate           direct check of the raw loss against a heldout_loss.py-style evaluation with t fixed to t*
                         (verbatim copy of heldout_loss.losses with t replaced) and of canonical_posterior's time
Re-runnable: every stage skips outputs that exist.
"""
import argparse
from collections import defaultdict
import json
import math
import os
import sys
import time
import zlib

import numpy as np

from at_selected_common import (HERE, BETAS, NUS, RULE_NOTE, TASK_DIR, D_TASK, protocol_t, selection_rows,
                                update_table, write_table, heatmap, fmt3)

OUT = HERE/'at_selected'
CODE = __import__('pathlib').Path('/home/coder/project/lid-repo/worktrees/lid-gent-flow-20261120')
DATA = __import__('pathlib').Path('/home/coder/project/lid-repo/data/lid_benchmarks_exact/benchmarks')
sys.path.insert(0, str(CODE)); sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE/'loss_exact'))
N, D, CHUNK, NCHUNK, SEED, RADIUS_SEED = 1000, 30, 16, 4, 20261121, 20261122
DRAWS = CHUNK*NCHUNK          # 64 draws per point, as heldout_loss.py
KSTORE = 16                   # draws per point with stored Y / model outputs in the draws stage; draws 16..63 of the
                              # combinations that need them are stored by --stage draws_hi (exact posteriors use K <= 64)
KMAX_DEFAULT = 16
K0, TARGET_REL_SE = 2, 0.10


def combos():
    """(task, src) -> {selected index: (lambda, t*, condition)}; and the list of (rule, row)."""
    sel = selection_rows()
    cmb = defaultdict(dict)
    for rule, r in sel:
        k = int(r['selected_index'])
        if k not in cmb[(r['task'], r['src'])]:
            t, c = protocol_t(r['selected_lambda'])
            cmb[(r['task'], r['src'])][k] = (float(r['selected_lambda']), t, c)
    return cmb, sel


def ypath(task, src, k, hi=False):
    return OUT/'y'/task/src/(f'k{k:02d}_hi.npy' if hi else f'k{k:02d}.npy')


def load_y(task, src, k, j0, j1):
    """Y rows of draws j0..j1-1 (row j*1000 + i); draws < 16 from the draws stage, 16..63 from draws_hi."""
    if j1 <= KSTORE:
        return np.load(ypath(task, src, k), mmap_mode='r')[j0*N:j1*N]
    assert j0 >= KSTORE
    return np.load(ypath(task, src, k, True), mmap_mode='r')[(j0-KSTORE)*N:(j1-KSTORE)*N]


def mpath_hi(src, seed, task, k):
    return OUT/'model_out'/src/f'seed{seed}'/f'{task}_k{k:02d}_hi.npz'


def mpath(src, seed, task, k):
    return OUT/'model_out'/src/f'seed{seed}'/f'{task}_k{k:02d}.npz'


def epath(task, src, k, j0, j1):
    return OUT/'exact'/task/src/f'k{k:02d}_j{j0:02d}-{j1:02d}.npz'


# ----------------------------------------------------------------------------------------------------------- draws (GPU)
def stage_draws():
    import torch
    from models import training
    from models.native_gent import kernel_score
    from safe_noise import safe_gent_noise
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    cmb, sel = combos()
    OUT.mkdir(exist_ok=True)
    # x per task (asserting identical query ids and normalisation for every model of the task)
    xs = {}
    for task, tdir in TASK_DIR.items():
        f = OUT/f'x_{task}.npz'
        ids0 = mean0 = scale0 = None
        for c in sorted((HERE/'runs').glob(f'*/seed*/{tdir}/complete.json')):
            ids = np.load(c.parent/'holdout_curve.npz')['query_ids']
            ck = torch.load(c.parent/'model.pt', map_location='cpu', weights_only=False)['normalization']
            if ids0 is None:
                ids0, mean0, scale0 = ids, np.asarray(ck['mean'], dtype=np.float64), float(ck['scale'])
                ds = json.loads(c.read_text())['cell']['dataset']
            assert np.array_equal(ids, ids0) and np.array_equal(np.asarray(ck['mean'], dtype=np.float64), mean0) \
                and float(ck['scale']) == scale0, c
        if not f.exists():
            raw = torch.as_tensor(np.load(DATA/ds/'train'/'coefficients.npy')[ids0], dtype=torch.float32, device='cuda')
            mean = torch.as_tensor(mean0, dtype=torch.float32, device='cuda').reshape(1, -1)
            x = (raw-mean)/scale0
            np.savez(f, x=x.cpu().numpy(), query_ids=ids0, mean=mean0, scale=scale0, dataset=ds)
        xs[task] = torch.as_tensor(np.load(f)['x'], device='cuda')
        print(task, 'x', tuple(xs[task].shape), flush=True)
    srcs = sorted({s for (_, s) in cmb})
    t_all = None
    for src in srcs:
        b, n = src[1:].split('_n'); beta, nu = float(b), float(n)
        zf = OUT/'z'/f'{src}.npy'
        if not zf.exists():
            zf.parent.mkdir(parents=True, exist_ok=True)
            g = torch.Generator(device='cuda'); g.manual_seed(SEED)
            gr = torch.Generator(device='cuda'); gr.manual_seed(RADIUS_SEED)
            zs = []
            for _ in range(NCHUNK):
                torch.rand(CHUNK*N, device='cuda', generator=g)          # heldout_loss.py's t draw (unused here)
                zs.append(safe_gent_noise(torch.randn(CHUNK*N, D, device='cuda', generator=g), beta, nu, gr))
            np.save(zf, torch.cat(zs).cpu().numpy())
        z = torch.as_tensor(np.load(zf), device='cuda')
        assert torch.isfinite(z).all()
        for (task, s2), ks in cmb.items():
            if s2 != src:
                continue
            xx = xs[task].repeat(DRAWS, 1)                                 # row j*1000 + i = point i
            tv = xx-z
            ts = kernel_score(z, beta, nu) if b != 'inf' else None
            for k, (lam, tstar, cond) in sorted(ks.items()):
                yf = ypath(task, src, k)
                t = torch.full((DRAWS*N,), tstar, dtype=torch.float32, device='cuda')
                assert abs(float(t[0])-tstar) == 0 and float(999*t[0]) == cond
                y = t[:, None]*xx+(1-t[:, None])*z
                if not yf.exists():
                    yf.parent.mkdir(parents=True, exist_ok=True)
                    np.save(yf, y[:KSTORE*N].cpu().numpy())
                seeds = sorted({r['seed'] for _, r in sel if (r['task'], r['src'], int(r['selected_index'])) == (task, src, k)})
                for seed in seeds:
                    mf = mpath(src, seed, task, k)
                    if mf.exists():
                        continue
                    res = training.load_checkpoint(HERE/'runs'/src/f'seed{seed}'/TASK_DIR[task]/'model.pt', device='cuda')
                    model = res.model.eval()
                    with torch.no_grad():
                        mv = torch.cat([model(y[a:a+CHUNK*N], 999*t[a:a+CHUNK*N]) for a in range(0, DRAWS*N, CHUNK*N)])
                        lv = (mv-tv).square().mean(1).double()
                        out = dict(velocity=mv[:KSTORE*N].cpu().numpy(), Lv_all=lv.cpu().numpy())
                        if ts is not None:
                            ms = torch.cat([model.kernel_score_output(y[a:a+CHUNK*N], 999*t[a:a+CHUNK*N])
                                            for a in range(0, DRAWS*N, CHUNK*N)])
                            out.update(score=ms[:KSTORE*N].cpu().numpy(), Ls_all=(ms-ts).square().mean(1).double().cpu().numpy())
                    assert all(np.isfinite(v).all() for v in out.values()), mf
                    mf.parent.mkdir(parents=True, exist_ok=True)
                    np.savez(mf, t_star=tstar, lam=lam, condition=cond, **out)
                    del model, res
        print(src, 'done', flush=True)


def stage_equalize(skip=('spiral', 'spaghetti')):
    """Set the requested K of every selected-lambda combination of a (task, source) to the largest K requested for that
    (task, source), so that all seeds and both rules of a cell use the same Z draws (tasks in `skip` keep their own K)."""
    cmb, _ = combos()
    req = requested(); n = 0
    for (task, src), ks in cmb.items():
        if task in skip:
            continue
        mx = max(req.get(f'{task}/{src}/{k}', K0) for k in ks)
        for k in ks:
            if req.get(f'{task}/{src}/{k}', K0) < mx:
                req[f'{task}/{src}/{k}'] = mx; n += 1
    (OUT/'k_request.json').write_text(json.dumps(req, indent=0, sort_keys=True))
    print('equalized', n, 'combinations', flush=True)


def stage_draws_hi():
    """Y and model outputs of draws 16..63 for the combinations whose requested K exceeds 16 (same tensors and chunking as
    stage_draws, so the outputs equal the ones behind Lv_all / Ls_all; checked bitwise)."""
    import torch
    from models import training
    from models.native_gent import kernel_score
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    cmb, sel = combos()
    req = requested()
    for key, K in sorted(req.items()):
        if K <= KSTORE:
            continue
        task, src, k = key.split('/'); k = int(k)
        lam, tstar, cond = cmb[(task, src)][k]
        b, n = src[1:].split('_n'); beta, nu = float(b), float(n)
        x = torch.as_tensor(np.load(OUT/f'x_{task}.npz')['x'], device='cuda')
        z = torch.as_tensor(np.load(OUT/'z'/f'{src}.npy'), device='cuda')
        xx = x.repeat(DRAWS, 1)
        t = torch.full((DRAWS*N,), tstar, dtype=torch.float32, device='cuda')
        y = t[:, None]*xx+(1-t[:, None])*z
        assert np.array_equal(y[:KSTORE*N].cpu().numpy(), np.load(ypath(task, src, k)))
        yf = ypath(task, src, k, True)
        if not yf.exists():
            np.save(yf, y[KSTORE*N:].cpu().numpy())
        ts = kernel_score(z, beta, nu) if b != 'inf' else None
        seeds = sorted({r['seed'] for _, r in sel if (r['task'], r['src'], int(r['selected_index'])) == (task, src, k)})
        for seed in seeds:
            mf = mpath_hi(src, seed, task, k)
            if mf.exists():
                continue
            res = training.load_checkpoint(HERE/'runs'/src/f'seed{seed}'/TASK_DIR[task]/'model.pt', device='cuda')
            model = res.model.eval()
            M = np.load(mpath(src, seed, task, k))
            with torch.no_grad():
                mv = torch.cat([model(y[a:a+CHUNK*N], 999*t[a:a+CHUNK*N]) for a in range(KSTORE*N, DRAWS*N, CHUNK*N)])
                out = dict(velocity=mv.cpu().numpy())
                lv = (mv-(xx-z)[KSTORE*N:]).square().mean(1).double().cpu().numpy()
                assert np.array_equal(lv, M['Lv_all'][KSTORE*N:]), (key, seed)
                if ts is not None:
                    ms = torch.cat([model.kernel_score_output(y[a:a+CHUNK*N], 999*t[a:a+CHUNK*N]) for a in range(KSTORE*N, DRAWS*N, CHUNK*N)])
                    out['score'] = ms.cpu().numpy()
                    ls = (ms-ts[KSTORE*N:]).square().mean(1).double().cpu().numpy()
                    assert np.array_equal(ls, M['Ls_all'][KSTORE*N:]), (key, seed)
            np.savez(mf, **out)
            del model, res
        print('draws_hi', key, 'K', K, flush=True)


# ---------------------------------------------------------------------------------------------------------- exact (CPU)
def requested():
    f = OUT/'k_request.json'
    return json.loads(f.read_text()) if f.exists() else {}


def blocks(K):
    """draw blocks [j0, j1) covering 0..K: [0, 2), [2, 4), [4, 8), [8, 16)."""
    out, j0 = [], 0
    for j1 in (2, 4, 8, 16, 32, 64):
        if j1 > K:
            break
        out.append((j0, j1)); j0 = j1
    return out


def job_list():
    cmb, _ = combos()
    req = requested()
    jobs = []
    for (task, src), ks in cmb.items():
        for k in ks:
            K = req.get(f'{task}/{src}/{k}', K0)
            for j0, j1 in blocks(K):
                jobs.append((task, src, k, j0, j1))
    cost = dict(sphere4=0.3, gaussian4=1.5, exp=10, uniform=12, crescent=30, spiral=40, spaghetti=50)
    jobs.sort(key=lambda j: -cost[j[0]]*(j[4]-j[3]))
    return jobs


def exact_job(task, src_tag, k, j0, j1, sp_cache):
    import common as C
    import post_curves as PC
    import post_mc as PM
    from run_exact import run_block, TOL
    xz = np.load(OUT/f'x_{task}.npz')
    c, mean = float(xz['scale']), xz['mean'].astype(np.float64)
    y = load_y(task, src_tag, k, j0, j1).astype(np.float64)
    tstar = float(np.load(mpath_any(task, src_tag, k))['t_star'])
    B = len(y)
    t = np.full(B, tstar)
    yr = mean+c*y/t[:, None]; lam = c*(1-t)/t
    src = C.Src(src_tag)
    if task == 'spaghetti' and 'sp' not in sp_cache:
        sp_cache['sp'] = PC.Spaghetti()
    sp = sp_cache.get('sp')
    rng = np.random.default_rng(zlib.crc32(f'at_selected/{task}/{src_tag}/k{k}/j{j0}'.encode()))
    res = run_block(task, src, y, t, yr, lam, c, mean, 0, rng, sp)
    level = np.zeros(B, dtype=np.int8)
    for lev in (1, 2):                                     # refinement exactly as run_exact.main
        if task in PM.DIM:
            bad = np.nonzero(res['ess'] < 500)[0]
        else:
            rel = np.maximum(res['err_v']/np.maximum(res['floor_v'], 1e-300),
                             res['err_s']/np.maximum(res['floor_s'], 1e-300) if src.has_score else 0)
            bad = np.nonzero(rel > TOL)[0]
        if len(bad) == 0:
            break
        r2 = run_block(task, src, y[bad], t[bad], yr[bad], lam[bad], c, mean, lev, rng, sp)
        for kk in res:
            res[kk][bad] = r2[kk]
        level[bad] = lev
    if not src.has_score:
        for kk in ('sstar', 'floor_s', 'err_s', 'var_s', 'sstar_quad'):
            res.pop(kk)
    assert np.isfinite(res['vstar']).all() and np.isfinite(res['floor_v']).all(), (task, src_tag, k)
    return dict(level=level, t_star=tstar, **res)


def mpath_any(task, src, k):
    for seed in (0, 1, 2):
        f = mpath(src, seed, task, k)
        if f.exists():
            return f
    raise FileNotFoundError((task, src, k))


def stage_exact_worker(wid):
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    sp_cache = {}
    done = 0
    for task, src, k, j0, j1 in job_list():
        out = epath(task, src, k, j0, j1)
        if out.exists():
            continue
        try:
            mpath_any(task, src, k)
        except FileNotFoundError:                          # draws stage not finished for this combination
            continue
        if not ypath(task, src, k, hi=j1 > KSTORE).exists():
            continue
        lock = out.with_suffix('.lock')
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            continue
        os.write(fd, f'{wid} {os.getpid()}'.encode()); os.close(fd)
        if out.exists():                                   # finished by another worker between the checks
            lock.unlink(missing_ok=True); continue
        t0 = time.time()
        try:
            res = exact_job(task, src, k, j0, j1, sp_cache)
            tmp = out.with_suffix('.tmp.npz')
            np.savez_compressed(tmp, seconds=time.time()-t0, **res)
            os.replace(tmp, out)
        finally:
            lock.unlink(missing_ok=True)
        done += 1
        lv = np.bincount(res['level'], minlength=3).tolist()
        msg = f'[w{wid}] {task} {src} k{k} j{j0}-{j1}: {time.time()-t0:.0f}s levels {lv}'
        if np.isfinite(res['ess']).any():
            msg += f' minESS {np.nanmin(res["ess"]):.0f}'
        print(msg, flush=True)
    print(f'[w{wid}] finished, {done} jobs', flush=True)


def stage_exact(workers):
    import subprocess
    for f in (OUT/'exact').rglob('*.lock') if (OUT/'exact').exists() else []:
        f.unlink()                                         # stale locks of an interrupted run
    jobs = [j for j in job_list() if not epath(*j).exists()]
    print(len(jobs), 'exact jobs pending', flush=True)
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    procs = [subprocess.Popen([sys.executable, '-B', __file__, '--stage', 'exact_worker', '--wid', str(w)], env=env)
             for w in range(workers)]
    rc = [p.wait() for p in procs]
    print('workers exit codes', rc, flush=True)


# ---------------------------------------------------------------------------------------------------------------- report
def mean_se2(a2d):
    """a2d (K, N): mean, se_Z (within-point variance over draws, points fixed), se_pop (cluster over points)."""
    K, n = a2d.shape
    m = float(a2d.mean())
    se_z = float(math.sqrt(a2d.var(0, ddof=1).sum()/K)/n) if K > 1 else float('nan')
    se_p = float(a2d.mean(0).std(ddof=1)/math.sqrt(n))
    return m, se_z, se_p


def ratio_se2(a, b):
    """U = mean a / mean b and its delta-method se_Z, se_pop from per-draw arrays (K, N)."""
    U = float(a.mean()/b.mean())
    inf = (a-U*b)/b.mean()
    _, sz, sp = mean_se2(inf)
    return U, sz, sp


def head_stats(m, T, e, floor_rb, V, L0_pop):
    """m, T, e (K, N, 30); floor_rb, V (K, N) sums over coordinates."""
    L = ((m-T)**2).sum(-1)/30
    exc = (((m-e)**2).sum(-1)-V)/30
    exc_raw = ((m-e)**2).sum(-1)/30
    LsD = (((T-e)**2).sum(-1)-V)/30
    cross = (((T-e)*(e-m)).sum(-1)+V)/30
    L0d = ((T-T.reshape(-1, 30).mean(0))**2).sum(-1)/30
    Ls = floor_rb/30
    o = {}
    for kk, a in (('L', L), ('exc', exc), ('exc_raw', exc_raw), ('LstarD', LsD), ('Lstar_rb', Ls), ('cross', cross), ('L0', L0d)):
        o[kk], o[kk+'_se_Z'], o[kk+'_se_pop'] = mean_se2(a)
    o['identity_maxabs'] = float(np.abs(L-(LsD+exc+2*cross)).max())
    o['U'], o['U_se_Z'], o['U_se_pop'] = ratio_se2(exc, L0d-LsD)
    o['L0_pop'] = L0_pop
    o['U_rb_pop'] = float(exc.mean()/(L0_pop-Ls.mean()))
    o['LstarD_minus_Lstar_rb'], o['LstarD_minus_Lstar_rb_se_Z'], o['LstarD_minus_Lstar_rb_se_pop'] = mean_se2(LsD-Ls)
    o['L_minus_LstarD'], o['L_minus_LstarD_se_Z'], o['L_minus_LstarD_se_pop'] = mean_se2(L-LsD)
    o['L_minus_Lstar_rb'], o['L_minus_Lstar_rb_se_Z'], o['L_minus_Lstar_rb_se_pop'] = mean_se2(L-Ls)
    o['top1pct_exc_share'] = float(np.sort(exc_raw.ravel())[-max(1, exc_raw.size//100):].sum()/exc_raw.sum())
    return o


def load_exact(task, src, k, K):
    parts = []
    for j0, j1 in blocks(K):
        f = epath(task, src, k, j0, j1)
        if not f.exists():
            break
        parts.append(np.load(f))
    if not parts:
        return None, 0
    Kgot = blocks(K)[len(parts)-1][1]
    keys = [kk for kk in parts[0].files if kk not in ('t_star', 'seconds')]
    return {kk: np.concatenate([p[kk] for p in parts]) for kk in keys} | dict(seconds=sum(float(p['seconds']) for p in parts)), Kgot


def model_outputs(src, seed, task, k, head, K):
    a = np.load(mpath(src, seed, task, k))[head]
    if K > KSTORE:
        a = np.concatenate([a, np.load(mpath_hi(src, seed, task, k))[head][:(K-KSTORE)*N]])
    return a[:K*N]


def stage_report(kmax=KMAX_DEFAULT, kmax_task=None):
    import common as C
    from analysis import L0_score
    cmb, sel = combos()
    req = requested()
    cache_z, cache_x, rows, combo_need = {}, {}, [], {}
    for rule, r in sel:
        task, src, seed, k = r['task'], r['src'], r['seed'], int(r['selected_index'])
        lam, tstar, cond = cmb[(task, src)][k]
        K = req.get(f'{task}/{src}/{k}', K0)
        E, Kgot = load_exact(task, src, k, K)
        mf = mpath(src, seed, task, k)
        if not mf.exists():
            continue
        M = np.load(mf)
        row = dict(rule=rule, rel=r['rel'], task=task, beta=r['beta'], nu=r['nu'], seed=seed, selected_index=k,
                   selected_lambda=lam, t_star=tstar, condition_999t=cond)
        Lv = M['Lv_all'].reshape(DRAWS, N)
        row['loss_velocity_raw64'], row['loss_velocity_raw64_se_Z'], row['loss_velocity_raw64_se_pop'] = mean_se2(Lv)
        if 'Ls_all' in M.files:
            Ls = M['Ls_all'].reshape(DRAWS, N)
            row['loss_score_raw64'], row['loss_score_raw64_se_Z'], row['loss_score_raw64_se_pop'] = mean_se2(Ls)
        else:
            row['loss_score_raw64'] = None
        row['loss_draws_raw'] = dict(points=N, draws_per_point=DRAWS)
        if E is not None:
            if src not in cache_z:
                cache_z[src] = np.load(OUT/'z'/f'{src}.npy', mmap_mode='r')
            if task not in cache_x:
                xz = np.load(OUT/f'x_{task}.npz')
                cache_x[task] = (xz['x'].astype(np.float64), float(np.trace(np.cov(xz['x'].astype(np.float64).T, bias=True)))/30+1.0)
            x, L0v = cache_x[task]
            S = C.Src(src)
            z = np.asarray(cache_z[src][:Kgot*N], dtype=np.float64).reshape(Kgot, N, 30)
            Tv = x[None]-z
            row['loss_K'] = Kgot; row['loss_exact_seconds_combo'] = E['seconds']
            row['loss_exact_levels'] = np.bincount(E['level'], minlength=3).tolist()
            if task in ('crescent', 'uniform'):
                row['loss_exact_min_ess'] = float(np.nanmin(E['ess']))
                row['loss_exact_max_var_over_floor_v'] = float((E['var_v']/E['floor_v']).max())
            else:
                row['loss_exact_max_err_over_floor_v'] = float((E['err_v']/np.maximum(E['floor_v'], 1e-300)).max())
            mv = model_outputs(src, seed, task, k, 'velocity', Kgot).astype(np.float64).reshape(Kgot, N, 30)
            row['loss_velocity'] = head_stats(mv, Tv, E['vstar'].reshape(Kgot, N, 30), E['floor_v'].reshape(Kgot, N),
                                              E['var_v'].reshape(Kgot, N), L0v)
            row['loss_gate_subsetL_vs_gpu_reldiff_v'] = float(abs(row['loss_velocity']['L']/Lv[:Kgot].mean()-1))
            if S.has_score:
                Ts = C.score_target(S, z.reshape(-1, 30)).reshape(Kgot, N, 30)
                ms = model_outputs(src, seed, task, k, 'score', Kgot).astype(np.float64).reshape(Kgot, N, 30)
                row['loss_score'] = head_stats(ms, Ts, E['sstar'].reshape(Kgot, N, 30), E['floor_s'].reshape(Kgot, N),
                                               E['var_s'].reshape(Kgot, N), L0_score(S))
                if task not in ('crescent', 'uniform'):
                    row['loss_exact_max_err_over_floor_s'] = float((E['err_s']/np.maximum(E['floor_s'], 1e-300)).max())
                row['loss_gate_subsetL_vs_gpu_reldiff_s'] = float(abs(row['loss_score']['L']/Ls[:Kgot].mean()-1))
            # common-draw variant: the first 2 draws per point (identical draw set for every model of a source)
            row['loss_velocity_K2'] = {kk: v for kk, v in head_stats(mv[:2], Tv[:2], E['vstar'].reshape(Kgot, N, 30)[:2],
                                                                       E['floor_v'].reshape(Kgot, N)[:2], E['var_v'].reshape(Kgot, N)[:2], L0v).items()
                                       if kk in ('U', 'U_se_Z', 'U_se_pop', 'exc', 'L', 'LstarD')}
            if S.has_score:
                row['loss_score_K2'] = {kk: v for kk, v in head_stats(ms[:2], Ts[:2], E['sstar'].reshape(Kgot, N, 30)[:2],
                                                                        E['floor_s'].reshape(Kgot, N)[:2], E['var_s'].reshape(Kgot, N)[:2],
                                                                        L0_score(S)).items()
                                        if kk in ('U', 'U_se_Z', 'U_se_pop', 'exc', 'L', 'LstarD')}
            row['loss_max_noise_norm'] = float(np.sqrt((z**2).sum(-1)).max())
            if task == 'gaussian4' and src == 'b2_ninf':
                q = np.isfinite(E['vstar_quad']).all(1)
                row['loss_gate_gauss_closed_vs_quad_v'] = float((((E['vstar']-E['vstar_quad'])**2).sum(1)[q]/E['floor_v'][q]).max())
                row['loss_gate_gauss_closed_vs_quad_s'] = float((((E['sstar']-E['sstar_quad'])**2).sum(1)[q]/E['floor_s'][q]).max())
            # K adequacy
            worst = 0.0
            for h in ('loss_velocity', 'loss_score'):
                if h in row:
                    worst = max(worst, row[h]['U_se_Z']/max(abs(row[h]['U']), 1e-300))
            row['loss_U_rel_se_Z_worst_head'] = worst
            key = f'{task}/{src}/{k}'
            if Kgot >= K:                                  # decide on more draws only once the requested K is complete
                combo_need[key] = max(combo_need.get(key, 0.0), worst)
        else:
            row['loss_K'] = 0
        rows.append(row)
    # next K request
    new_req = dict(req); n_up = 0
    for key, w in combo_need.items():
        K = req.get(key, K0)
        km = (kmax_task or {}).get(key.split('/')[0], kmax)
        if w > TARGET_REL_SE and K < km:
            new_req[key] = min(km, 2*K); n_up += 1
    (OUT/'k_request.json').write_text(json.dumps(new_req, indent=0, sort_keys=True))
    print(f'{len(rows)} rows; combos with U se_Z > {TARGET_REL_SE:.0%}: {sum(w > TARGET_REL_SE for w in combo_need.values())} '
          f'of {len(combo_need)}; requested K increased for {n_up}', flush=True)
    g = make_gates(rows)
    print(json.dumps(g, indent=1, default=float)[:5000])
    table = update_table(rows, 'loss')
    table['notes']['loss_description'] = __doc__
    table['notes']['loss_gates'] = g
    gfile = OUT/'gate_heldout.json'
    if gfile.exists():
        table['notes']['loss_gate_heldout_style'] = json.loads(gfile.read_text())
    write_table(table)
    plots(table['models'])


def make_gates(rows):
    g = {}
    for h in ('loss_velocity', 'loss_score'):
        H = [r for r in rows if h in r]
        if not H:
            continue
        hs = [r[h] for r in H]
        zc = np.array([s['cross']/max(s['cross_se_Z'], 1e-300) for s in hs])
        relse = np.array([s['U_se_Z']/max(abs(s['U']), 1e-300) for s in hs])
        g[h] = dict(n=len(H), K_counts={str(K): int(sum(r['loss_K'] == K for r in H)) for K in sorted({r['loss_K'] for r in H})},
                    min_exc_raw=float(min(s['exc_raw'] for s in hs)),
                    n_exc_debiased_below_minus_2se=int(sum(s['exc'] < -2*s['exc_se_Z'] for s in hs)),
                    n_LstarD_above_L=int(sum(s['LstarD'] > s['L'] for s in hs)),
                    n_LstarD_above_L_by_2se_Z=int(sum(s['L_minus_LstarD'] < -2*s['L_minus_LstarD_se_Z'] for s in hs)),
                    n_Lstar_rb_above_L=int(sum(s['Lstar_rb'] > s['L'] for s in hs)),
                    n_Lstar_rb_above_L_by_2se_pop=int(sum(s['L_minus_Lstar_rb'] < -2*s['L_minus_Lstar_rb_se_pop'] for s in hs)),
                    floor_direct_vs_rb_z_pop_rms=float(np.sqrt(np.mean([(s['LstarD_minus_Lstar_rb']/max(s['LstarD_minus_Lstar_rb_se_pop'], 1e-300))**2 for s in hs]))),
                    max_identity_abs=float(max(s['identity_maxabs'] for s in hs)),
                    cross_z_rms=float(np.sqrt((zc**2).mean())), cross_z_maxabs=float(np.abs(zc).max()),
                    cross_frac_abs_z_gt_3=float((np.abs(zc) > 3).mean()),
                    worst_cross=sorted([(r['rule'], r['rel'], round(float(z), 2)) for r, z in zip(H, zc)], key=lambda a: -abs(a[2]))[:5],
                    U_rel_se_Z_max=float(relse.max()), U_rel_se_Z_median=float(np.median(relse)),
                    n_U_rel_se_Z_above_10pct=int((relse > TARGET_REL_SE).sum()),
                    above_10pct=sorted([(r['rule'], r['rel'], round(float(v), 3), r['loss_K']) for r, v in zip(H, relse) if v > TARGET_REL_SE],
                                       key=lambda a: -a[2])[:40],
                    U_rel_se_pop_median=float(np.median([s['U_se_pop']/max(abs(s['U']), 1e-300) for s in hs])),
                    U_rel_se_pop_max=float(max(s['U_se_pop']/max(abs(s['U']), 1e-300) for s in hs)),
                    floor_direct_vs_rb_z_rms=float(np.sqrt(np.mean([(s['LstarD_minus_Lstar_rb']/max(s['LstarD_minus_Lstar_rb_se_Z'], 1e-300))**2 for s in hs]))))
    for hh in ('v', 's'):
        q = [r[f'loss_gate_subsetL_vs_gpu_reldiff_{hh}'] for r in rows if f'loss_gate_subsetL_vs_gpu_reldiff_{hh}' in r]
        if q:
            g[f'subset_L_numpy_vs_gpu_perdraw_max_reldiff_{hh}'] = float(max(q))
    gg = [r for r in rows if 'loss_gate_gauss_closed_vs_quad_v' in r]
    if gg:
        g['gaussian4_gauss_closed_vs_quadrature_max_dv2_over_floor'] = dict(
            velocity=max(r['loss_gate_gauss_closed_vs_quad_v'] for r in gg), score=max(r['loss_gate_gauss_closed_vs_quad_s'] for r in gg),
            n_models=len(gg))
    q = [r for r in rows if 'loss_exact_max_err_over_floor_v' in r]
    if q:
        g['quadrature_max_err_over_floor_v'] = max(r['loss_exact_max_err_over_floor_v'] for r in q)
        g['quadrature_max_err_over_floor_s'] = max(r.get('loss_exact_max_err_over_floor_s', 0) for r in q)
    q = [r for r in rows if 'loss_exact_min_ess' in r]
    if q:
        g['mc_min_ess'] = min(r['loss_exact_min_ess'] for r in q)
        g['mc_max_var_over_floor_v'] = max(r['loss_exact_max_var_over_floor_v'] for r in q)
    return g


def plots(rows):
    caveat = ('Caution: the Bayes floor (loss of the exact conditional mean) differs by source and by t*, so raw losses of different '
              'cells are not a like-for-like measure of model quality.')
    for rule, suf in (('full', ''), ('lam1', '_lam1')):
        R = [r for r in rows if r['rule'] == rule]
        tsum = 't* = 1/(1+λ*) in float32, the time at which the measurement calls the model for λ*'
        for head, betas, tgt in (('velocity', BETAS+['inf'], 'velocity head, target X − Z, with the ball'),
                                 ('score', BETAS, 'kernel-score head, target ψ(Z) = −∇log p_Z(Z), no ball')):
            vals = defaultdict(dict)
            for r in R:
                v = r.get(f'loss_{head}_raw64')
                if v is not None:
                    vals[(r['task'], r['beta'], r['nu'])][r['seed']] = v
            n = sum(len(v) for v in vals.values())
            heatmap(vals, betas, HERE/f'heatmap_loss_at_selected_{head}{suf}.png',
                    f'Raw held-out loss at the selected time t* ({tgt}), mean over the 30 coordinates\nmean over X ~ uniform on the 1000 '
                    f'held-out points and 64 draws per point of Z ~ the model\'s own noise, Y = t* X + (1 − t*) Z\n{tsum}; {RULE_NOTE[rule]}; mean over '
                    f'seeds ± seed sd; {n} models. Lower = lighter.\n{caveat}', fmt=fmt3,
                    ratio_title='loss / loss(Gaussian cell), geom. mean over tasks')
            vals = defaultdict(dict); flags = {}; Ks = defaultdict(list)
            for r in R:
                h = r.get(f'loss_{head}')
                if h is None:
                    continue
                vals[(r['task'], r['beta'], r['nu'])][r['seed']] = 1000*h['U']
                flags.setdefault((r['task'], r['beta'], r['nu']), False)
                if h['U_se_Z'] > TARGET_REL_SE*abs(h['U']):
                    flags[(r['task'], r['beta'], r['nu'])] = True
                Ks[r['loss_K']].append(1)
            n = sum(len(v) for v in vals.values())
            kinfo = ' / '.join(f'{K}: {len(v)}' for K, v in sorted(Ks.items()))
            heatmap(vals, betas, HERE/f'heatmap_unlearned_at_selected_{head}{suf}.png',
                    f'Unlearned fraction U(t*) = E_(X,Z)[excess] / (E_(X,Z)[L0] − E_(X,Z)[L*]) at the selected time t* = 1/(1+λ*), in units of 10⁻³; '
                    f'{tgt}\nX ~ uniform on the 1000 held-out points, Z ~ the model\'s own noise, Y = t* X + (1 − t*) Z;  K draws of Z per point '
                    f'(models with K = {kinfo})\nexcess = |model − exact conditional mean|²/30, L* = |target − exact conditional mean|²/30 '
                    f'(Bayes floor), L0 = |target − its mean over the draws|²/30\n{RULE_NOTE[rule]}; mean over '
                    f'seeds ± seed sd; {n} models; * = se of U over the Z draws > 10% of U for some seed. Lower = lighter.',
                    fmt=lambda v: f'{v:.3g}', flags=flags, ratio_title='U / U(Gaussian cell), geom. mean over tasks')


# ------------------------------------------------------------------------------------------------------------------ gate
def stage_gate():
    """Raw loss at t* for a few models: (a) this script's stored per-draw losses vs (b) a verbatim copy of
    heldout_loss.losses with t replaced by t* (same generators, chunking, expressions); and canonical_posterior's time."""
    import torch
    from models import training
    from models.native_gent import kernel_score
    from safe_noise import safe_gent_noise
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    cmb, sel = combos()
    picks = [('full', 'b2_ninf/seed0/e8__e8_gaussian4_pca__coefficients'), ('full', 'b3_n2.5/seed1/e1__e1_spiral_pca__coefficients'),
             ('lam1', 'b8_n5/seed2/e8__e8_spaghetti_pca__coefficients'), ('full', 'binf_ninf/seed0/e2__e2_uniform_pca__coefficients')]
    out = []
    for rule, rel in picks:
        r = next(rr for ru, rr in sel if ru == rule and rr['rel'] == rel)
        task, src, seed, k = r['task'], r['src'], r['seed'], int(r['selected_index'])
        lam, tstar, cond = cmb[(task, src)][k]
        beta, nu = float(r['beta']), float(r['nu'])
        run = HERE/'runs'/rel
        res = training.load_checkpoint(run/'model.pt', device='cuda')
        model = res.model.eval()
        # heldout_loss.py main(): x from coefficients.npy rows query_ids, checkpoint normalisation
        cj = json.loads((run/'complete.json').read_text())
        ids = np.load(run/'holdout_curve.npz')['query_ids']
        raw = torch.as_tensor(np.load(DATA/cj['cell']['dataset']/'train'/'coefficients.npy')[ids], dtype=torch.float32, device='cuda')
        mean = torch.as_tensor(np.asarray(res.normalization_mean), dtype=torch.float32, device='cuda').reshape(1, -1)
        x = (raw-mean)/float(res.normalization_scale)
        has_score = r['beta'] != 'inf'
        # --- verbatim heldout_loss.losses with t := t*
        with torch.no_grad():
            g = torch.Generator(device='cuda'); g.manual_seed(SEED)
            gr = torch.Generator(device='cuda'); gr.manual_seed(RADIUS_SEED)
            n, d = x.shape
            lv, ls = torch.zeros(n, device='cuda', dtype=torch.float64), torch.zeros(n, device='cuda', dtype=torch.float64)
            xx = x.repeat(CHUNK, 1)
            for _ in range(DRAWS//CHUNK):
                t = 0.001+0.999*torch.rand(CHUNK*n, device='cuda', generator=g)
                t = torch.full_like(t, tstar)                                    # the only change: t fixed to t*
                z = safe_gent_noise(torch.randn(CHUNK*n, d, device='cuda', generator=g), beta, nu, gr)
                y = t[:, None]*xx+(1-t[:, None])*z; c = 999*t
                lv += (model(y, c)-(xx-z)).square().mean(1).double().view(CHUNK, n).sum(0)
                if has_score:
                    ls += (model.kernel_score_output(y, c)-kernel_score(z, beta, nu)).square().mean(1).double().view(CHUNK, n).sum(0)
            lv, ls = (lv/DRAWS).cpu().numpy(), (ls/DRAWS).cpu().numpy()
            # canonical_posterior time: q(x, lambda*) == t* x + (1 - t*) v(t* x, 999 t*) with this script's t*
            q = model.canonical_posterior(x[:64], float(lam))
            tt = torch.full((64,), tstar, device='cuda', dtype=torch.float32)
            q2 = tt[:, None]*x[:64]+(1-tt)[:, None]*model(tt[:, None]*x[:64], 999*tt)
        M = np.load(mpath(src, seed, task, k))
        mine_v = M['Lv_all'].reshape(DRAWS, N).mean(0)
        row = dict(rule=rule, rel=rel, lam=lam, t_star=tstar, velocity_heldout_style=float(lv.mean()), velocity_this_script=float(mine_v.mean()),
                   velocity_per_point_maxabs=float(np.abs(lv-mine_v).max()),
                   canonical_posterior_time_maxabs=float((q-q2).abs().max()))
        if has_score:
            mine_s = M['Ls_all'].reshape(DRAWS, N).mean(0)
            row.update(score_heldout_style=float(ls.mean()), score_this_script=float(mine_s.mean()),
                       score_per_point_maxabs=float(np.abs(ls-mine_s).max()))
        print(row, flush=True)
        out.append(row)
    (OUT/'gate_heldout.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--stage', required=True, choices=['draws', 'draws_hi', 'equalize', 'exact', 'exact_worker', 'report', 'gate', 'plots'])
    p.add_argument('--kmax', type=int, default=KMAX_DEFAULT, help='report: largest K (draws per point) it may request')
    p.add_argument('--kmax-task', default='', help='report: per-task override, e.g. spiral:16,spaghetti:32')
    p.add_argument('--workers', type=int, default=8); p.add_argument('--wid', type=int, default=0)
    a = p.parse_args()
    if a.stage == 'draws':
        stage_draws()
    elif a.stage == 'exact':
        stage_exact(a.workers)
    elif a.stage == 'exact_worker':
        stage_exact_worker(a.wid)
    elif a.stage == 'report':
        stage_report(a.kmax, {kv.split(':')[0]: int(kv.split(':')[1]) for kv in a.kmax_task.split(',') if kv})
    elif a.stage == 'draws_hi':
        stage_draws_hi()
    elif a.stage == 'equalize':
        stage_equalize()
    elif a.stage == 'plots':
        plots(json.loads((HERE/'at_selected_table.json').read_text())['models'])
    else:
        stage_gate()
