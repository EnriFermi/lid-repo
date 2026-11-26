"""Exact Jacobian trace by Monte Carlo for the two uniform-solid tasks (crescent, uniform), every generalized-t source.

Generating laws in raw PCA coefficients (seed_pilot/exact_reference.py docstring):
  crescent : X = 3u, (u1, u2) uniform on {u1^2 + u2^2 <= 1, u1^2 + (u2 - 0.1)^2 >= 0.899^2}, u3 ~ U[-1, 1]   (d = 3)
  uniform  : X_1..20 iid U[-3, 3]                                                                              (d = 20)
Posterior p(x | y) proportional to 1_S(x) f(|y - x| / (lam s)) on the d-dim subspace, i.e. x = y - lam Z_a with Z_a from
the RESTRICTED kernel (density proportional to f(|z| / s) on R^d; kern.py), conditioned on x in S.  With h(Z) =
(|Z|^2 gamma, Z, Z gamma) the trace is T = E[|Z|^2 gamma] - E[Z] . E[Z gamma] under that conditional law.
Three estimators per (point, lam, source); the one with the smallest delta-method standard error is kept:
  A0  plain rejection: Z_a ~ restricted kernel (N_A draws, shared over points and lam), accept if y - lam Z_a in S;
  A1  rejection with the exact control variate E[h(Z_a)] = (d, 0, 0) (integration by parts; symmetry):
      E[h | acc] = (E[h] - E[h 1_rej]) / (1 - P(rej)), so only rejected draws carry noise (exact when nothing is rejected);
  B   self-normalised importance sampling with proposal Uniform(S) (N_B draws), weight f(|y - x| / (lam s)).
SE = delta-method standard error of T for the chosen estimator; we also store the effective sample size (A: accepted
draws; B: 1 / sum of squared normalised weights) and flag cells with ESS < 1000.

  python -B mc.py --task crescent|uniform [--gaussian-only] [--n 2000000] [--seed 0]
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
IS_BELOW_ACCEPTANCE = 0.3     # compute the uniform-proposal SNIS only where the rejection acceptance is below this
MIN_ACCEPTED = 1000           # rejection estimators need >= 1000 accepted draws
MIN_REJECTED_CV = 30          # control-variate estimator: no rejected draw at all, or >= 30 of them (SE from rejected draws)
MIN_ESS_IS = 10000            # SNIS needs effective sample size >= 1e4
KEYS = dict(crescent='e7__e7_crescent_moon_radius3.0__coefficients', uniform='e2__e2_uniform_pca__coefficients')
DIM = dict(crescent=3, uniform=20)


def in_support(task, x):
    """x (..., d) -> bool (...)."""
    if task == 'uniform':
        return (x.abs() <= 3).all(-1)
    x1, x2, x3 = x[..., 0], x[..., 1], x[..., 2]
    return (x1*x1+x2*x2 <= 9) & (x1*x1+(x2-0.3)**2 >= 2.697**2) & (x3.abs() <= 3)


def uniform_draws(task, n, gen):
    d = DIM[task]
    out = []
    got = 0
    while got < n:
        x = (torch.rand(2*n, d, dtype=f64, device=dev, generator=gen)*2-1)*3
        x = x[in_support(task, x)]
        out.append(x); got += len(x)
    return torch.cat(out)[:n]


def accept_mask(task, y, lam, Z):
    """bool (L, N): y - lam_l Z_j in S."""
    if task == 'uniform':
        # convex box containing y: accepted iff lam <= Lambda_j = min_i bound_i (ray from y along -Z_j)
        up = torch.where(Z > 0, (y+3)/Z.clamp_min(1e-300), torch.full_like(Z, torch.inf))
        dn = torch.where(Z < 0, (3-y)/(-Z).clamp_min(1e-300), torch.full_like(Z, torch.inf))
        Lam = torch.minimum(up, dn).amin(1)
        return lam[:, None] <= Lam[None, :]
    out = []
    for l in lam:
        out.append(in_support(task, y[None]-l*Z))
    return torch.stack(out)


def est_rejection(acc, V, d, cv):
    """acc (L, N) float, V (N, 1+2d) = [|Z|^2 g, Z, Z g].  Returns T, SE, ESS (L,)."""
    N = V.shape[0]
    if not cv:
        n_acc = acc.sum(1)
        G = (acc@V)/n_acc.clamp_min(1)[:, None]                 # (L, 1+2d) E[h | acc]
    else:
        rej = 1-acc
        P = 1-rej.mean(1)
        mu = torch.zeros(V.shape[1], dtype=f64, device=dev); mu[0] = d
        Ehr = (rej@V)/N
        G = (mu[None]-Ehr)/P.clamp_min(1e-300)[:, None]
    m, n = G[:, 1:1+d], G[:, 1+d:]
    T = G[:, 0]-(m*n).sum(1)
    # influence coefficients on h: dT = dG0 - n . dm - m . dG_n
    c = torch.cat([torch.ones_like(T)[:, None], -n, -m], 1)    # (L, 1+2d)
    hc = V@c.T                                                 # (N, L)   h_j . c
    Gc = (G*c).sum(1)                                          # (L,)
    if not cv:
        n_acc = acc.sum(1)
        phi = acc.T*(hc-Gc[None])                              # (N, L), mean-zero over accepted
        var = (phi*phi).sum(0)/n_acc.clamp_min(1)**2
        ess = n_acc
    else:
        rej = (1-acc).T
        P = 1-rej.mean(0)
        phi = -rej*(hc-Gc[None])/P.clamp_min(1e-300)[None]
        phi = phi-phi.mean(0, keepdim=True)
        var = (phi*phi).sum(0)/N**2
        ess = torch.full_like(T, float(N))
    return T, var.clamp_min(0).sqrt(), ess


def est_uniform_is(Xu, y, lam, src):
    """Xu (N, d) uniform on S. Returns T, SE, ESS (L,)."""
    Dv = Xu-y[None]
    d2 = (Dv*Dv).sum(1)
    z2 = d2[:, None]/lam[None]**2                              # (N, L)
    lw = src.logf_z2(z2)
    w = torch.softmax(lw, 0)                                   # (N, L)
    g = src.gamma_z2(z2)
    A = (w*d2[:, None]*g).sum(0)
    m = w.T@Dv; n = (w*g).T@Dv                                 # (L, d)
    T = (A-(m*n).sum(1))/lam**2
    Dn = Dv@n.T; Dm = Dv@m.T                                   # (N, L)
    psi = d2[:, None]*g-A[None]-Dn-g*Dm+2*(m*n).sum(1)[None]
    var = (w*w*psi*psi).sum(0)/lam**4
    ess = 1/(w*w).sum(0)
    return T, var.clamp_min(0).sqrt(), ess


def run(task, srcs, n, seed):
    key = KEYS[task]; d = DIM[task]
    x, lam_p, lam, tref = kern.load_points(key)
    y_all = torch.as_tensor(x[:, :d], dtype=f64, device=dev); lt = torch.as_tensor(lam, dtype=f64, device=dev)
    assert np.abs(x[:, d:]).max() == 0
    S, P, L = len(srcs), len(x), len(lam)
    T = np.zeros((S, P, L)); SE = np.zeros((S, P, L)); ESS = np.zeros((S, P, L)); which = np.zeros((S, P, L), dtype=np.int8)
    allT = np.zeros((3, S, P, L)); allSE = np.zeros((3, S, P, L))
    gen = torch.Generator(device=dev); gen.manual_seed(seed)
    Xu = uniform_draws(task, n, gen)
    t0 = time.time()
    for si, src in enumerate(srcs):
        Z = src.sample_restricted(n, d, dev, gen)
        z2 = (Z*Z).sum(1); g = src.gamma_z2(z2)
        V = torch.cat([(z2*g)[:, None], Z, Z*g[:, None]], 1)
        for p in range(P):
            y = y_all[p]
            acc = accept_mask(task, y, lt, Z).to(f64)
            n_acc = acc.sum(1); n_rej = n-n_acc
            Ts = torch.full((3, L), torch.nan, dtype=f64, device=dev); Ss = torch.full_like(Ts, torch.inf)
            Es = torch.zeros_like(Ts)
            for k, cv in ((0, False), (1, True)):
                Ts[k], Ss[k], Es[k] = est_rejection(acc, V, d, cv)
            use_is = (n_acc/n) < IS_BELOW_ACCEPTANCE            # SNIS only where rejection is inefficient
            if use_is.any():
                li = torch.nonzero(use_is).squeeze(1)
                Ts[2, li], Ss[2, li], Es[2, li] = est_uniform_is(Xu, y, lt[li], src)
            fin = torch.isfinite(Ts) & torch.isfinite(Ss)
            ok = fin.clone()
            ok[0] &= n_acc >= MIN_ACCEPTED
            ok[1] &= ((n_rej == 0) | (n_rej >= MIN_REJECTED_CV)) & (n_acc >= MIN_ACCEPTED)
            ok[2] &= Es[2] >= MIN_ESS_IS
            Ss_sel = torch.where(ok, Ss, torch.full_like(Ss, torch.inf))
            k = Ss_sel.argmin(0)
            idx = torch.arange(L, device=dev)
            good = ok[k, idx]
            T[si, p] = torch.where(good, Ts[k, idx], torch.full_like(Ts[0], torch.nan)).cpu().numpy()
            SE[si, p] = torch.where(good, Ss[k, idx], torch.full_like(Ss[0], torch.inf)).cpu().numpy()
            ESS[si, p] = Es[k, idx].cpu().numpy()
            which[si, p] = torch.where(good, k, torch.full_like(k, -1)).cpu().numpy()
            allT[:, si, p] = Ts.cpu().numpy(); allSE[:, si, p] = Ss.cpu().numpy()
        print(f'  {task} {src.tag} done {time.time()-t0:.0f}s  max SE {SE[si].max():.2e}  cells without a valid estimator '
              f'{int((which[si] < 0).sum())}', flush=True)
    return T, SE, ESS, which, allT, allSE, lam_p, lam, tref


def main():
    p = argparse.ArgumentParser(); p.add_argument('--task', required=True, choices=list(KEYS))
    p.add_argument('--gaussian-only', action='store_true'); p.add_argument('--n', type=int, default=2_000_000)
    p.add_argument('--seed', type=int, default=0); p.add_argument('--tag', default='')
    a = p.parse_args()
    srcs = [kern.gaussian_source()] if a.gaussian_only else kern.sources()
    T, SE, ESS, which, allT, allSE, lam_p, lam, tref = run(a.task, srcs, a.n, a.seed)
    tags = [s.tag for s in srcs]
    g = tags.index('b2_ninf')
    refs = {'pilot_exact_reference': tref}
    if a.task == 'crescent' and (HERE/'crescent_gauss_ref.npz').exists():
        refs['semi_analytic_crescent_gauss_ref'] = np.load(HERE/'crescent_gauss_ref.npz')['T']
    gate = dict(n=a.n, seed=a.seed, chosen_counts=np.bincount(which.ravel()+1, minlength=4).tolist(),
                chosen_names=['none', 'rejection', 'rejection+cv', 'uniform SNIS'], max_se_all=float(SE[np.isfinite(SE)].max()),
                n_cells_without_estimator=int((which < 0).sum()))
    for name, R in refs.items():
        dif = T[g]-R; se = SE[g]; pos = se > 0
        zsc = dif[pos]/se[pos]
        gate[name] = dict(max_abs_diff=float(np.nanmax(np.abs(dif))), mean_abs_diff=float(np.nanmean(np.abs(dif))),
                          max_rel_diff=float(np.nanmax(np.abs(dif)/np.maximum(np.abs(R), 1e-12))),
                          frac_within_3se=float((np.abs(dif) <= 3*se+1e-12).mean()), max_abs_z=float(np.nanmax(np.abs(zsc))),
                          rms_z=float(np.sqrt(np.nanmean(zsc**2))), n_zero_se=int((se == 0).sum()),
                          n_zero_se_and_diff_gt_1em6=int(((se == 0) & (np.abs(dif) > 1e-6)).sum()))
    print(json.dumps(gate, indent=1))
    out = HERE/(f'{a.task}{"_gaussian_only" if a.gaussian_only else ""}{a.tag}.npz')
    np.savez_compressed(out, T=T, err=SE, err_kind='Monte Carlo delta-method standard error', ess=ESS, which=which,
                        which_names=np.array(['rejection', 'rejection+control variate', 'uniform-proposal SNIS']),
                        allT=allT, allSE=allSE, sources=np.array(tags), lam=lam_p, lam_raw=lam, Tref_gauss=tref,
                        method=f'Monte Carlo, N = {a.n} draws per estimator, restricted kernel', gate=json.dumps(gate))
    print(out)


if __name__ == '__main__':
    main()
