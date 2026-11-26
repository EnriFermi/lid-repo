"""Exact Jacobian trace by deterministic quadrature for sphere4, gaussian4 and exp, every generalized-t source.

Generating laws in raw PCA coefficients (seed_pilot/exact_reference.py docstring), c_k = (+-3, +-3, 0, ...):
  sphere4   : 1/4 each uniform on the sphere of radius R_k = 3^{1-k} in R^6 around c_k
  gaussian4 : 1/4 each N(c_k, 9^{-k} I_5)
  exp       : s ~ U[0, 8], th ~ U[0, 2 pi), X = (s - 4, 3 e^{-s} sin th, 3 e^{-s} cos th)
The kernel is radial around y, so each component reduces by symmetry:
  sphere4   : x - c_k = R (cos th e + sin th v), e = (y - c_k)/|y - c_k|, v uniform on the orthogonal unit sphere;
              uniform measure on S^5 -> density of th proportional to sin^4 th on [0, pi]; 1-D Gauss-Legendre in th.
  gaussian4 : x - c_k = a e + b v (v uniform on S^3 orthogonal to e): density proportional to
              exp(-(a^2 + b^2) / (2 sigma_k^2)) b^3; 2-D Gauss-Legendre in (a, b).
  exp       : u = th - phi_y in [0, pi] (|y - x| depends on cos u only); 2-D Gauss-Legendre in (s, u) with a u-window per s,
              both directions after a sinh map centred on the peak (core width lam z_one), see graded().
  The v-average removes the orthogonal part of E[D_vec], so E[D_vec] = sum_k P(k | y) E[(axial part) | k] e_k.
Windows: kernel factor cut where f < e^-80 of its peak (|y - x| > lam z_cut80), Gaussian factor cut at 90 nats; the
dropped prior mass is below e^-80 (the prior is normalised) and negligible against the posterior mass.
Error estimate: |T(n) - T(n/2)| with n Gauss-Legendre nodes per dimension (n/2 is the coarser rule).

  python -B quad2.py --task sphere4|gaussian4|exp [--gaussian-only]
"""
import argparse
import functools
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
CENTERS = torch.tensor([[3., 3.], [-3., -3.], [3., -3.], [-3., 3.]], dtype=f64)
KEYS = dict(sphere4='e8__e8_sphere4_pca__coefficients', gaussian4='e8__e8_gaussian4_pca__coefficients',
            exp='e6__e6_exp_pca__coefficients')
NODES = dict(sphere4=(2000,), gaussian4=(384, 256), exp=(384, 384))


@functools.lru_cache(maxsize=None)
def gl(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return torch.as_tensor(x, dtype=f64, device=dev), torch.as_tensor(w, dtype=f64, device=dev)


def zcut(src, nats=80.):
    return src.z_at_nats(nats)


def finish(logm, parts, lam):
    """logm (..., K): log component masses; parts dict of per-component normalised moments (..., K) with keys
    'a' (axial E[D]), 'ga' (axial E[D gamma]), 'g2' (E[|D|^2 gamma]); 'e' (..., K, p) axis unit vectors.
    Returns T (...)."""
    P = torch.softmax(logm, -1)
    ED = (P[..., None]*parts['a'][..., None]*parts['e']).sum(-2)
    EDg = (P[..., None]*parts['ga'][..., None]*parts['e']).sum(-2)
    A = (P*parts['g2']).sum(-1)
    return (A-(ED*EDg).sum(-1))/lam**2


def sphere4(y, lam, src, n):
    """y (B, 30), lam (L,) raw -> T (B, L)."""
    p = 6
    xg, wg = gl(n)
    B, L, K = len(y), len(lam), 4
    yy = y[:, :p]
    c = torch.zeros(K, p, dtype=f64, device=dev); c[:, :2] = CENTERS.to(dev)
    R = torch.tensor([3.0**(1-k) for k in range(K)], dtype=f64, device=dev)
    dvec = yy[:, None, :]-c[None]                      # (B, K, p)
    rho = dvec.norm(dim=-1).clamp_min(1e-300)          # (B, K)
    e = dvec/rho[..., None]
    W = lam*zcut(src)                                  # (L,)
    cosmax = (rho[:, None]**2+R**2-W[None, :, None]**2)/(2*R*rho[:, None])   # (B, L, K)
    thmax = torch.arccos(cosmax.clamp(-1, 1))
    th = thmax[..., None]*(xg+1)/2                     # (B, L, K, n)
    wt = thmax[..., None]*wg/2
    d2 = rho[:, None, :, None]**2+R[:, None]**2-2*R[:, None]*rho[:, None, :, None]*torch.cos(th)
    d2 = d2.clamp_min(0)+(y[:, p:]**2).sum(1)[:, None, None, None]
    z2 = d2/lam[None, :, None, None]**2
    lf = src.logf_z2(z2)
    lw = torch.log(wt.clamp_min(1e-300))+4*torch.log(torch.sin(th).clamp_min(1e-300))+lf
    lw = torch.where(wt > 0, lw, torch.full_like(lw, -torch.inf))
    gam = src.gamma_z2(z2)
    ax = R[:, None]*torch.cos(th)-rho[:, None, :, None]   # axial part of D_vec
    mx = lw.amax(dim=(-1, -2), keepdim=True)
    mx = torch.where(torch.isfinite(mx), mx, torch.zeros_like(mx))
    w = torch.exp(lw-mx)
    I0 = w.sum(-1)
    logm = torch.log(I0.clamp_min(1e-300))+mx[..., 0]+math.log(1/K)-math.log(3*math.pi/8)
    logm = torch.where(I0 > 0, logm, torch.full_like(logm, -torch.inf))
    I0s = I0.clamp_min(1e-300)
    parts = dict(a=(w*ax).sum(-1)/I0s, ga=(w*ax*gam).sum(-1)/I0s, g2=(w*d2*gam).sum(-1)/I0s,
                 e=e[:, None].expand(B, L, K, p))
    return finish(logm, parts, lam)


def gaussian4(y, lam, src, n):
    na, nb = n
    p = 5
    xa, wa = gl(na); xb, wb = gl(nb)
    B, L, K = len(y), len(lam), 4
    yy = y[:, :p]
    c = torch.zeros(K, p, dtype=f64, device=dev); c[:, :2] = CENTERS.to(dev)
    sig = torch.tensor([3.0**(-k) for k in range(K)], dtype=f64, device=dev)
    dvec = yy[:, None, :]-c[None]
    rho = dvec.norm(dim=-1).clamp_min(1e-300)
    e = dvec/rho[..., None]
    W = lam*zcut(src)
    Gw = math.sqrt(2*90.)*sig                          # (K,)
    lo = torch.maximum(-Gw[None, None, :], rho[:, None, :]-W[None, :, None])     # (B, L, K)
    hi = torch.minimum(Gw[None, None, :], rho[:, None, :]+W[None, :, None])
    hi = torch.maximum(hi, lo)
    bh = torch.minimum(Gw[None, None, :], W[None, :, None]).expand(B, L, K)
    a = lo[..., None]+(hi-lo)[..., None]*(xa+1)/2        # (B, L, K, na)
    wa_ = (hi-lo)[..., None]*wa/2
    b = bh[..., None]*(xb+1)/2                           # (B, L, K, nb)
    wb_ = bh[..., None]*wb/2
    s2 = sig**2
    # log of Gaussian density part (normalised) * b^3 * |S^3| * weights
    lga = -a**2/(2*s2[:, None])+torch.log(wa_.clamp_min(1e-300))           # (B, L, K, na)
    lgb = -b**2/(2*s2[:, None])+3*torch.log(b)+torch.log(wb_.clamp_min(1e-300))  # (B, L, K, nb)
    lnorm = -2.5*torch.log(2*math.pi*s2)+math.log(2*math.pi**2)+math.log(1/K)     # (K,)
    ax = a-rho[:, None, :, None]                                           # axial D, (B, L, K, na)
    d2 = ax[..., :, None]**2+b[..., None, :]**2+(y[:, p:]**2).sum(1)[:, None, None, None, None]
    z2 = d2/lam[None, :, None, None, None]**2
    lw = lga[..., :, None]+lgb[..., None, :]+src.logf_z2(z2)
    valid = (hi > lo)[..., None, None]
    lw = torch.where(valid, lw, torch.full_like(lw, -torch.inf))
    gam = src.gamma_z2(z2)
    mx = lw.amax(dim=(-1, -2, -3), keepdim=True)
    mx = torch.where(torch.isfinite(mx), mx, torch.zeros_like(mx))
    w = torch.exp(lw-mx)
    I0 = w.sum((-1, -2))
    logm = torch.log(I0.clamp_min(1e-300))+mx[..., 0, 0]+lnorm
    logm = torch.where(I0 > 0, logm, torch.full_like(logm, -torch.inf))
    I0s = I0.clamp_min(1e-300)
    axb = ax[..., :, None]
    parts = dict(a=(w*axb).sum((-1, -2))/I0s, ga=(w*axb*gam).sum((-1, -2))/I0s, g2=(w*d2*gam).sum((-1, -2))/I0s,
                 e=e[:, None].expand(B, L, K, p))
    return finish(logm, parts, lam)


def graded(lo, hi, w, xg, wg):
    """Gauss-Legendre nodes on [lo, hi] (offsets from the peak at 0, lo <= 0 <= hi) after the map off = w sinh(xi):
    node spacing ~ w near the peak and proportional to |off| in the tail (resolves a narrow core and an algebraic tail).
    Returns offsets and weights (d off), shapes (..., n)."""
    xlo, xhi = torch.asinh(lo/w), torch.asinh(hi/w)
    xi = xlo[..., None]+(xhi-xlo)[..., None]*(xg+1)/2
    off = w[..., None]*torch.sinh(xi)
    wt = (xhi-xlo)[..., None]*wg/2*w[..., None]*torch.cosh(xi)
    return off, wt


def exp_task(y, lam, src, n):
    """(s, u) quadrature, both directions sinh-graded around the peak (s = s_y; u = 0) with core width
    lam * z_one (s) and lam * z_one / sqrt(r rho) (u)."""
    ns, nu_ = n
    xs, ws = gl(ns); xu, wu = gl(nu_)
    B, L = len(y), len(lam)
    sy = (y[:, 0]+4)                                    # (B,)
    rho = torch.hypot(y[:, 1], y[:, 2])                 # (B,)
    rest = (y[:, 3:]**2).sum(1)
    W = lam*zcut(src)                                   # (L,)
    wc = (lam*src.z_one).expand(B, L)                   # core width (B, L)
    lo = (sy[:, None]-W[None]).clamp(0, 8)-sy[:, None]; hi = (sy[:, None]+W[None]).clamp(0, 8)-sy[:, None]
    ds, wsn = graded(lo, hi, wc, xs, ws)                # (B, L, ns)
    s = sy[:, None, None]+ds
    r = 3*torch.exp(-s)
    cosmax = (r**2+rho[:, None, None]**2+ds**2-W[None, :, None]**2)/(2*r*rho[:, None, None])
    umax = torch.arccos(cosmax.clamp(-1, 1))            # (B, L, ns)
    wu_core = (wc[..., None]/torch.sqrt(r*rho[:, None, None])).clamp_min(1e-300)
    u, wun = graded(torch.zeros_like(umax), umax, wu_core, xu, wu)   # (B, L, ns, nu)
    rc = r[..., None]*torch.cos(u)                      # r cos u
    d2 = ds[..., None]**2+rho[:, None, None, None]**2+r[..., None]**2-2*rho[:, None, None, None]*rc+rest[:, None, None, None]
    d2 = d2.clamp_min(0)
    z2 = d2/lam[None, :, None, None]**2
    wtot = wsn[..., None]*wun
    lw = torch.log(wtot.clamp_min(1e-300))+src.logf_z2(z2)
    lw = torch.where(wtot > 0, lw, torch.full_like(lw, -torch.inf))
    gam = src.gamma_z2(z2)
    mx = lw.amax(dim=(-1, -2), keepdim=True)
    w = torch.exp(lw-mx); w = w/w.sum((-1, -2), keepdim=True)
    dsb = ds[..., None]
    E0 = (w*dsb).sum((-1, -2)); E0g = (w*dsb*gam).sum((-1, -2))
    E1 = (w*rc).sum((-1, -2))-rho[:, None]; E1g = (w*(rc-rho[:, None, None, None])*gam).sum((-1, -2))
    A = (w*d2*gam).sum((-1, -2))
    return (A-E0*E0g-E1*E1g)/lam**2


FUN = dict(sphere4=sphere4, gaussian4=gaussian4, exp=exp_task)
CHUNK = dict(sphere4=64, gaussian4=1, exp=2)


def run(task, srcs):
    key = KEYS[task]
    x, lam_p, lam, tref = kern.load_points(key)
    y = torch.as_tensor(x, dtype=f64, device=dev); lt = torch.as_tensor(lam, dtype=f64, device=dev)
    n = NODES[task]; n2 = tuple(max(8, k//2) for k in n)
    S, N, L = len(srcs), len(x), len(lam)
    T = np.zeros((S, N, L)); T2 = np.zeros((S, N, L))
    t0 = time.time()
    for si, src in enumerate(srcs):
        for i in range(0, N, CHUNK[task]):
            yb = y[i:i+CHUNK[task]]
            arg = n if task != 'sphere4' else n[0]
            arg2 = n2 if task != 'sphere4' else n2[0]
            T[si, i:i+len(yb)] = FUN[task](yb, lt, src, arg).cpu().numpy()
            T2[si, i:i+len(yb)] = FUN[task](yb, lt, src, arg2).cpu().numpy()
        print(f'  {task} {src.tag} done {time.time()-t0:.0f}s', flush=True)
    return T, np.abs(T-T2), lam_p, lam, tref


def main():
    p = argparse.ArgumentParser(); p.add_argument('--task', required=True, choices=list(KEYS))
    p.add_argument('--gaussian-only', action='store_true')
    a = p.parse_args()
    srcs = [kern.gaussian_source()] if a.gaussian_only else kern.sources()
    T, err, lam_p, lam, tref = run(a.task, srcs)
    tags = [s.tag for s in srcs]
    g = tags.index('b2_ninf')
    dif = T[g]-tref
    gate = dict(max_abs_diff=float(np.abs(dif).max()), mean_abs_diff=float(np.abs(dif).mean()),
                max_abs_diff_per_lam=np.abs(dif).max(0).tolist(), max_quad_err_gauss=float(err[g].max()),
                max_quad_err_all=float(err.max()), finite=bool(np.isfinite(T).all()))
    print(json.dumps({k: v for k, v in gate.items() if k != 'max_abs_diff_per_lam'}, indent=1))
    out = HERE/(f'{a.task}_gaussian_only.npz' if a.gaussian_only else f'{a.task}.npz')
    np.savez_compressed(out, T=T, err=err, err_kind='quadrature |T(n) - T(n/2)|, n Gauss-Legendre nodes per dimension',
                        sources=np.array(tags), lam=lam_p, lam_raw=lam, Tref_gauss=tref,
                        method=f'Gauss-Legendre quadrature after radial-symmetry reduction, nodes {NODES[a.task]}',
                        gate=json.dumps(gate))
    print(out)


if __name__ == '__main__':
    main()
