"""Posterior moments by self-normalised importance sampling for the two uniform-solid tasks (crescent, uniform).

  crescent : X = 3u, (u1, u2) uniform on {u1^2 + u2^2 <= 1, u1^2 + (u2 - 0.1)^2 >= 0.899^2}, u3 ~ U[-1, 1]     (d = 3)
  uniform  : X_1..20 iid U[-3, 3]                                                                                (d = 20)
Target on the d-dim span: pi(x) proportional to 1_S(x) k(|x - y'_A|), k(r) = f(sqrt(r^2 + rest) / (lam s)) (rest = |y'_perp|^2).
Proposal: equal-weight mixture (balance heuristic: weight = pi(x) / sum_j alpha_j q_j(x), every q_j evaluated at every draw) of
  q1  kernel-shaped: x = y'_A + v, v radial with |v| from a 400-shell tabulation of r^(d-1) k(r) (shell probabilities from the
      midpoint value; uniform-in-volume within a shell, so q1 is an exactly known piecewise-constant density),
  q2  Uniform(S),
  q3  (uniform task only) product of N(y'_i, sigma^2) truncated to [-3, 3], sigma^2 = per-coordinate variance of q1.
Because every weight is exact, the estimator is consistent whatever the tabulation quality.  Per draw we return the moments,
the effective sample size ESS = 1 / sum w~^2, and delta-method variances of E[X_A] (sum w~^2 |x - m|^2) and of the score
mean (sum w~^2 |h - h_mean|^2, h = psi(Z) on the span part and y'_perp gamma / lam off it), used to de-bias the excess.
"""
import math

import numpy as np
from scipy.special import log_ndtr, ndtri_exp

DIM = dict(crescent=3, uniform=20)
N_SHELL = 400
LOG_VOL = dict(crescent=math.log(math.pi*(9-2.697**2)*6), uniform=20*math.log(6))


def in_support(task, x):
    if task == 'uniform':
        return (np.abs(x) <= 3).all(-1)
    x1, x2, x3 = x[..., 0], x[..., 1], x[..., 2]
    return (x1*x1+x2*x2 <= 9) & (x1*x1+(x2-0.3)**2 >= 2.697**2) & (np.abs(x3) <= 3)


def uniform_support(task, shape, rng):
    d = DIM[task]
    if task == 'uniform':
        return rng.uniform(-3, 3, size=(*shape, d))
    n = int(np.prod(shape)); out = np.empty((0, d));
    while len(out) < n:
        x = rng.uniform(-3, 3, size=(int(n/0.14)+64, d))
        out = np.concatenate([out, x[in_support(task, x)]])
    return out[:n].reshape(*shape, d)


def _log_unit_sphere(d):
    return math.log(2)+(d/2)*math.log(math.pi)-math.lgamma(d/2)


def shells(src, rest, lam, d):
    """Radial tabulation per draw: edges (B, N+1), log shell probability (B, N), log shell volume (B, N)."""
    W2, core = src.window(rest, lam)
    rmax = np.sqrt(np.maximum(W2-rest, 1e-300))
    if src.ball:
        rmax = np.sqrt(np.maximum((lam*src.s)**2-rest, 1e-300))
    r1 = np.minimum(1e-3*np.sqrt(core), rmax/N_SHELL)
    j = np.arange(N_SHELL)
    q = np.exp(np.log(rmax/r1)/(N_SHELL-1))
    edges = np.concatenate([np.zeros((len(rest), 1)), r1[:, None]*q[:, None]**j], 1)
    edges[:, -1] = rmax
    lo, hi = edges[:, :-1], edges[:, 1:]
    with np.errstate(divide='ignore'):
        lratio = d*(np.log(lo)-np.log(hi))
    lvol = _log_unit_sphere(d)-math.log(d)+d*np.log(hi)+np.log(-np.expm1(lratio))
    mid = (lo+hi)/2
    lk = src.logf_z2((mid*mid+rest[:, None])/lam[:, None]**2)
    lp = lk+lvol
    lp = lp-np.logaddexp.reduce(lp, axis=1, keepdims=True)
    var = (np.exp(lp)*mid*mid).sum(1)/d
    return edges, lp, lvol, var


def sample_q1(edges, lp, d, n, rng):
    B = len(edges)
    cdf = np.cumsum(np.exp(lp), 1); cdf /= cdf[:, -1:]
    u = rng.random((B, n))
    jb = np.minimum(np.stack([np.searchsorted(cdf[b], u[b]) for b in range(B)]), lp.shape[1]-1)
    lo = np.take_along_axis(edges[:, :-1], jb, 1); hi = np.take_along_axis(edges[:, 1:], jb, 1)
    with np.errstate(divide='ignore'):
        ratio = np.exp(d*(np.log(lo)-np.log(hi)))
    r = hi*(ratio+rng.random((B, n))*(1-ratio))**(1/d)
    g = rng.standard_normal((B, n, d))
    return r[..., None]*g/np.linalg.norm(g, axis=-1, keepdims=True)


def logq1(v, edges, lp, lvol):
    r = np.linalg.norm(v, axis=-1)                                        # (B, n)
    B = len(edges)
    jb = np.stack([np.searchsorted(edges[b], r[b], side='right')-1 for b in range(B)])
    inside = (jb >= 0) & (jb < lp.shape[1]) & (r <= edges[:, -1:])
    jc = np.clip(jb, 0, lp.shape[1]-1)
    out = np.take_along_axis(lp-lvol, jc, 1)
    return np.where(inside, out, -np.inf)


def _tn_setup(y, sigma):
    a = (-3-y)/sigma[:, None]; b = (3-y)/sigma[:, None]
    flip = a > 0
    a2 = np.where(flip, -b, a); b2 = np.where(flip, -a, b)
    la, lb = log_ndtr(a2), log_ndtr(b2)
    logZ = lb+np.log(-np.expm1(la-lb))
    return flip, la, lb, logZ


def sample_q3(y, sigma, n, rng):
    flip, la, lb, logZ = _tn_setup(y, sigma)
    u = rng.random((len(y), n, y.shape[1]))
    lp = lb[:, None]+np.log(u+(1-u)*np.exp(la-lb)[:, None])
    xs = ndtri_exp(np.minimum(lp, -1e-300))
    xs = np.where(flip[:, None], -xs, xs)
    return np.clip(y[:, None]+sigma[:, None, None]*xs, -3, 3)


def logq3(x, y, sigma):
    _, _, _, logZ = _tn_setup(y, sigma)
    xi = (x-y[:, None])/sigma[:, None, None]
    out = (-0.5*xi*xi-0.5*math.log(2*math.pi)-np.log(sigma)[:, None, None]-logZ[:, None]).sum(-1)
    return np.where((np.abs(x) <= 3).all(-1), out, -np.inf)


def mc_moments(task, src, yr, lam, n, rng):
    """yr (B, 30) raw y', lam (B,) raw.  n = draws per mixture component."""
    d = DIM[task]
    yA, rest = yr[:, :d], (yr[:, d:]**2).sum(1)
    B = len(yr)
    edges, lp, lvol, var = shells(src, rest, lam, d)
    v1 = sample_q1(edges, lp, d, n, rng)
    xs = [yA[:, None]+v1, uniform_support(task, (B, n), rng)]
    if task == 'uniform':
        sigma = np.sqrt(var)
        xs.append(sample_q3(yA, sigma, n, rng))
    x = np.concatenate(xs, 1)                                             # (B, K n, d)
    K = len(xs)
    v = x-yA[:, None]
    d2A = (v*v).sum(-1)
    d2 = d2A+rest[:, None]
    z2 = d2/lam[:, None]**2
    ins = in_support(task, x)
    with np.errstate(divide='ignore'):
        lpi = np.where(ins, src.logf_z2(z2), -np.inf)
        lqs = [logq1(v, edges, lp, lvol), np.where(ins, -LOG_VOL[task], -np.inf)]
        if task == 'uniform':
            lqs.append(logq3(x, yA, sigma))
        lq = np.logaddexp.reduce(np.stack(lqs), axis=0)-math.log(K)
        lw = lpi-lq
    lw = np.where(np.isfinite(lw), lw, -np.inf)
    mx = lw.max(1, keepdims=True)
    w = np.exp(lw-np.where(np.isfinite(mx), mx, 0)); w = w/w.sum(1, keepdims=True)
    gam = src.gamma_z2(z2)
    m = np.einsum('bn,bnd->bd', w, x)
    g1 = np.einsum('bn,bnd->bd', w*gam, v)
    out = dict(m=m, v2=(w*d2A).sum(1), g0=(w*gam).sum(1), g1=g1, g2=(w*d2*gam*gam).sum(1))
    w2 = w*w
    out['ess'] = 1/w2.sum(1)
    dm = x-m[:, None]
    out['var_m'] = (w2*(dm*dm).sum(-1)).sum(1)                           # tr Var of the estimate of E[X_A] (raw)
    if src.has_score:
        hA = -v*gam[..., None]/lam[:, None, None]                         # psi on the span: (y'_A - x) gamma / lam
        hP = gam/lam[:, None]                                             # off span: y'_perp * gamma / lam
        sA = -g1/lam[:, None]; sP = out['g0']/lam
        rp2 = rest
        dev = ((hA-sA[:, None])**2).sum(-1)+rp2[:, None]*(hP-sP[:, None])**2
        out['var_s'] = (w2*dev).sum(1)
    return out
