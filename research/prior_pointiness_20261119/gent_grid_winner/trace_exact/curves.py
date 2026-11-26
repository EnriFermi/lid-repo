"""Exact Jacobian trace for the two 1-parameter curve tasks (spiral, spaghetti), every generalized-t source.

Generating laws in raw PCA coefficients (seed_pilot/exact_reference.py docstring):
  spiral    : t ~ U[1, 100],      X = (sin t^2 / t, cos t^2 / t), other 28 coordinates 0
  spaghetti : th ~ U[0, 2 pi),    X_i = sin((i + 2) th), i = 0..19, other 10 coordinates 0
Posterior over the curve parameter: p(t | y) proportional to f(|y - x(t)| / (lam s)) (uniform parameter density), so every
posterior expectation is a 1-D integral over the parameter, computed by the midpoint rule on N nodes, thinned to stride
st for each lam (node spacing <= H_FRAC * lam * min_source z_one, z_one = |z| where the kernel drops by 1 nat) and
capped so that the curve itself stays resolved (spiral >= 1e6 nodes, spaghetti >= 1e5 nodes), and
windowed to nodes within lam * max_source z_cut of y (z_cut: kernel down by e^-60 from its peak; y lies on the curve).
Trace from the moments (kern.py docstring).  Quadrature error estimate per (point, lam, source): |T(st) - T(2 st)|,
T(2 st) = the same rule on every second node (a 2x coarser rule; conservative for this spectrally convergent rule).

  python -B curves.py --task spiral|spaghetti [--gaussian-only]
Writes trace_exact/<task>.npz: T, err (n_src, 256, 29), sources, lam, lam_raw, and for the Gaussian source the gate
numbers vs seed_pilot exact_reference (rows 0..255).
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

import kern

HERE = Path(__file__).resolve().parent
torch.set_num_threads(4)
dev = 'cuda'
f64 = torch.float64
H_FRAC = 0.4


def build(task):
    if task == 'spiral':
        N = 80_000_000
        t = (torch.arange(N, dtype=f64, device=dev)+0.5)*(99/N)+1
        G = torch.stack([torch.sin(t*t)/t, torch.cos(t*t)/t], 1); del t
        gap = 2.3*99/N          # |dx/dt| = sqrt(4 + 1/t^4) <= 2.24 on [1, 100]
        return G, gap, 'e1__e1_spiral_pca__coefficients', N//1_000_000, None   # stride cap: >= 1e6 nodes (inner turn radius 0.01)
    N = 20_000_000
    th = (torch.arange(N, dtype=f64, device=dev)+0.5)*(2*math.pi/N)
    G = torch.empty(N, 20, dtype=f64, device=dev)
    for i in range(20):
        G[:, i] = torch.sin((i+2)*th)
    del th
    gap = 57.6*2*math.pi/N      # |dx/dth| <= sqrt(sum_{k=2}^{21} k^2) = 57.5
    # periodic curve: the thinned rule must stay uniform across th = 0, so st and 2 st must divide N
    allowed = np.array([k for k in range(1, N//2+1) if (N//2) % k == 0 and k <= N//100_000])
    return G, gap, 'e8__e8_spaghetti_pca__coefficients', N//100_000, allowed      # stride cap: >= 1e5 nodes (harmonics <= 21)


def moments_to_trace(w_log, D, d2, gam, lam):
    """w_log (n, S) log weights, D (n, a), d2 (n,), gam (n, S) -> T (S,)."""
    w = torch.softmax(w_log, 0)                          # (n, S)
    A = (w*(d2[:, None]*gam)).sum(0)                     # E |D|^2 gamma
    m = w.T@D                                            # (S, a)  E D
    mg = (w*gam).T@D                                     # (S, a)  E D gamma
    return (A-(m*mg).sum(1))/lam**2


def run(task, srcs):
    G, gap, key, st_max, allowed = build(task)
    x, lam_p, lam, tref = kern.load_points(key)
    a = G.shape[1]
    S, L, n = len(srcs), len(lam), len(x)
    T = np.zeros((S, n, L)); T2 = np.zeros((S, n, L)); nsel = np.zeros((n, L), dtype=np.int64)
    z_one = min(s.z_one for s in srcs); z_cut = max(s.z_cut for s in srcs)
    G2 = (G*G).sum(1)
    t0 = time.time()
    for i in range(n):
        q = torch.as_tensor(x[i, :a], dtype=f64, device=dev)
        rest = float((x[i, a:]**2).sum())
        d2_all = (G2-2*(G@q)+(q*q).sum()).clamp_min(0)
        for j, l in enumerate(lam):
            st = min(st_max, max(1, int(H_FRAC*l*z_one/gap)))
            if allowed is not None:
                st = int(allowed[allowed <= st].max())
            d2s = d2_all[::st]
            thr = (l*z_cut)**2
            pos = torch.nonzero(d2s <= thr).squeeze(1)
            if len(pos) < 16:      # window must hold >= 16 nodes (y lies on the curve)
                raise RuntimeError(f'{task} point {i} lam {l}: only {len(pos)} nodes in window')
            Dv = G[pos*st]-q                                   # exact differences
            d2 = (Dv*Dv).sum(1)+rest
            z2 = (d2/l**2)[:, None]
            logw = torch.stack([s.logf_z2(z2[:, 0]) for s in srcs], 1)
            gam = torch.stack([s.gamma_z2(z2[:, 0]) for s in srcs], 1)
            T[:, i, j] = moments_to_trace(logw, Dv, d2, gam, l).cpu().numpy()
            ev = (pos % 2) == 0
            T2[:, i, j] = moments_to_trace(logw[ev], Dv[ev], d2[ev], gam[ev], l).cpu().numpy()
            nsel[i, j] = len(pos)
        if i % 32 == 0:
            print(f'  {task} point {i}/{n}  {time.time()-t0:.0f}s', flush=True)
    return T, np.abs(T-T2), nsel, lam_p, lam, tref


def main():
    p = argparse.ArgumentParser(); p.add_argument('--task', required=True, choices=['spiral', 'spaghetti'])
    p.add_argument('--gaussian-only', action='store_true')
    a = p.parse_args()
    srcs = [kern.gaussian_source()] if a.gaussian_only else kern.sources()
    T, err, nsel, lam_p, lam, tref = run(a.task, srcs)
    tags = [s.tag for s in srcs]
    g = tags.index('b2_ninf')
    dif = T[g]-tref
    gate = dict(max_abs_diff=float(np.abs(dif).max()), mean_abs_diff=float(np.abs(dif).mean()),
                max_abs_diff_per_lam=np.abs(dif).max(0).tolist(), max_quad_err_gauss=float(err[g].max()),
                max_quad_err_all=float(err.max()), max_rel_quad_err_all=float((err/np.maximum(np.abs(T), 1e-3)).max()),
                min_nodes_in_window=int(nsel.min()))
    print(json.dumps({k: v for k, v in gate.items() if k != 'max_abs_diff_per_lam'}, indent=1))
    out = HERE/(f'{a.task}_gaussian_only.npz' if a.gaussian_only else f'{a.task}.npz')
    np.savez_compressed(out, T=T, err=err, err_kind='quadrature |T(st) - T(2st)|', sources=np.array(tags), lam=lam_p,
                        lam_raw=lam, Tref_gauss=tref, method=f'1-D midpoint quadrature over the curve parameter, H_FRAC={H_FRAC}',
                        gate=json.dumps(gate))
    print(out)


if __name__ == '__main__':
    main()
