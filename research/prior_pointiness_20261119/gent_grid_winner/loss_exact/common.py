"""Shared pieces of the exact held-out FM loss decomposition (loss_exact/).

Notation (one draw).  Normalised units: X = held-out point, Z ~ noise source (full 30-D kernel), t, Y = t X + (1 - t) Z.
In raw PCA coefficients (x_raw = mean + scale * x):  y' = mean + scale * y / t,  lam_raw = scale * (1 - t) / t, and
    p(x_raw | Y = y)  proportional to  mu(x_raw) f(|y' - x_raw| / (lam_raw s))        (mu = population data law),
Z = (y' - X_raw) / lam_raw.  The data law lives on the first `a` raw coordinates (raw coordinates a..29 of every data
point are exactly 0), so |y' - x|^2 = |y'_A - x_A|^2 + rest, rest = |y'_perp|^2 (the off-span part of y' enters every
kernel evaluation; it is NOT dropped - y is a generic noisy point).
Posterior moments returned by every task routine (expectations over X ~ p(. | Y = y)):
    m  = E[X_A]                          (B, a)
    v2 = E|X_A - y'_A|^2                 (B,)
    g0 = E[gamma]                        (B,)        gamma = gamma(|Z|), psi(z) = z gamma(|z|) (kernel_score convention)
    g1 = E[(X_A - y'_A) gamma]           (B, a)
    g2 = E[(|X_A - y'_A|^2 + rest) gamma^2]   (B,)
finalize() turns them into the exact velocity v* = E[X - Z | y] = (E[X | y] - y) / (1 - t), the exact score
s* = E[psi(Z) | y] = E[D gamma] / lam_raw (D = y' - X_raw), and the per-draw Bayes floors (conditional expectations given
y, i.e. Rao-Blackwellised):  floor_v = tr Cov(X | y) / (1 - t)^2,  floor_s = E[|psi(Z)|^2 | y] - |s*|^2  (sums over the 30
coordinates; divide by 30 for the per-coordinate loss).
"""
import functools
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
GRID = HERE.parent
CODE = Path('/home/coder/project/lid-repo/worktrees/lid-gent-flow-20261120')
sys.path.insert(0, str(CODE)); sys.path.insert(0, str(GRID))
from models.native_gent import unit_variance_scale   # noqa: E402

D = 30
C_NATS = 60.0        # kernel windows: cut where f is e^-60 below its value at the nearest support point
SOURCES = [f'b{b}_n{n}' for b in ['2', '3', '4', '8'] for n in ['2.5', '3', '5', '10', '30', 'inf']] + ['binf_ninf']
TASKS = ['e1__e1_spiral_pca__coefficients', 'e2__e2_uniform_pca__coefficients', 'e6__e6_exp_pca__coefficients',
         'e7__e7_crescent_moon_radius3.0__coefficients', 'e8__e8_gaussian4_pca__coefficients',
         'e8__e8_spaghetti_pca__coefficients', 'e8__e8_sphere4_pca__coefficients']
SHORT = dict(zip(TASKS, ['spiral', 'uniform', 'exp', 'crescent', 'gaussian4', 'spaghetti', 'sphere4']))
KEY = {v: k for k, v in SHORT.items()}
SPAN = dict(spiral=2, uniform=20, exp=3, crescent=3, gaussian4=5, spaghetti=20, sphere4=6)   # raw coordinates used
D_TASK = dict(spiral=1, uniform=20, exp=2, crescent=3, gaussian4=5, spaghetti=1, sphere4=5)  # intrinsic dimension


class Src:
    """Noise source (beta, nu) on R^30; the ball (beta = inf) is the uniform ball of radius s = sqrt(32)."""

    def __init__(self, tag):
        b, n = tag[1:].split('_n')
        self.tag = tag
        self.beta, self.nu = float(b), float(n)
        self.ball = math.isinf(self.beta)
        self.finite = not math.isinf(self.nu)
        self.gaussian = self.beta == 2 and not self.finite
        self.has_score = not self.ball
        self.s = unit_variance_scale(D, self.beta, self.nu)

    def nats(self, r):
        """-log f(r), r = |z| / s."""
        r = np.asarray(r, dtype=np.float64)
        if self.ball:
            return np.where(r <= 1, 0.0, np.inf)
        rb = r**self.beta
        if self.finite:
            return (self.nu+D)/self.beta*np.log1p(rb/self.nu)
        return rb/self.beta

    def r_at(self, n):
        n = np.asarray(n, dtype=np.float64)
        rb = self.nu*np.expm1(n*self.beta/(self.nu+D)) if self.finite else n*self.beta
        return rb**(1/self.beta)

    def logf_z2(self, z2):
        """log f(|z| / s) from |z|^2."""
        if self.ball:
            return np.where(z2 <= self.s**2, 0.0, -np.inf)
        r2 = z2/self.s**2
        rb = r2 if self.beta == 2 else r2**(self.beta/2)
        if self.finite:
            return -(self.nu+D)/self.beta*np.log1p(rb/self.nu)
        return -rb/self.beta

    def gamma_z2(self, z2):
        """gamma(|z|), psi(z) = z gamma(|z|) (models.native_gent.kernel_score); Gaussian: 1; ball: 0 (unused)."""
        if self.ball:
            return np.zeros_like(z2)
        r2 = z2/self.s**2
        if self.beta == 2:
            rpow, rb = np.ones_like(r2), r2
        else:
            rpow, rb = r2**((self.beta-2)/2), r2**(self.beta/2)
        if self.finite:
            return (self.nu+D)*rpow/(self.nu+rb)/self.s**2
        return rpow/self.s**2

    def window(self, d2min, lam, nats=C_NATS):
        """Kernel window and core around the nearest support point (raw units).
        d2min = (upper bound on) the smallest |y' - x|^2 over the support (rest included); lam = lam_raw.
        Returns W2 (cut: f(sqrt(W2) / (lam s)) = e^-nats f(sqrt(d2min) / (lam s))) and core = increase of |y' - x|^2 over
        d2min at which f drops by one nat.  Ball: W2 = (lam s)^2 (its edge; never below d2min, see below), core = W2 - d2min."""
        d2min = np.asarray(d2min, dtype=np.float64)
        ls = lam*self.s
        if self.ball:
            W2 = np.maximum(ls**2*np.ones_like(d2min), d2min*(1+1e-9))   # float32 rounding of y can put the nearest
            return W2, np.maximum(W2-d2min, 1e-300)                       # point a hair outside the ball edge
        n0 = self.nats(np.sqrt(d2min)/ls)
        W2 = (ls*self.r_at(n0+nats))**2
        core = (ls*self.r_at(n0+1.0))**2-d2min
        return W2, np.maximum(core, 1e-300)


def score_target(src, z):
    """psi(z) (N, 30) in float64."""
    z = np.asarray(z, dtype=np.float64)
    return z*src.gamma_z2((z*z).sum(-1))[..., None]


@functools.lru_cache(maxsize=None)
def gl(n):
    return np.polynomial.legendre.leggauss(n)


def graded(lo, hi, w, n):
    """n Gauss-Legendre nodes on [lo, hi] (offsets from a peak at 0, lo <= 0 <= hi) after off = w sinh(xi): spacing ~ w
    near the peak, proportional to |off| in the tail.  Returns (offsets, weights), shape (..., n)."""
    xg, wg = gl(n)
    xlo, xhi = np.arcsinh(lo/w), np.arcsinh(hi/w)
    xi = xlo[..., None]+(xhi-xlo)[..., None]*(xg+1)/2
    off = w[..., None]*np.sinh(xi)
    wt = (xhi-xlo)[..., None]*wg/2*w[..., None]*np.cosh(xi)
    return off, wt


def logsumexp(a, axis):
    m = np.max(a, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    with np.errstate(divide='ignore'):
        return np.log(np.sum(np.exp(a-m), axis=axis))+np.squeeze(m, axis)


def softmax(a, axis):
    m = np.max(a, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    e = np.exp(a-m)
    return e/np.sum(e, axis=axis, keepdims=True)


def load_draws(task):
    z = np.load(HERE/f'draws_{KEY[task]}.npz', allow_pickle=False)
    return {k: z[k] for k in z.files}


def raw_inputs(dr, si):
    """For source index si: y (P, J, 30) normalised float64, t (P, J), y' raw (P, J, 30), lam_raw (P, J)."""
    y = dr['y'][si].astype(np.float64); t = dr['t'].astype(np.float64)
    c, mean = float(dr['scale']), dr['mean'].astype(np.float64)
    yr = mean+c*y/t[..., None]
    return y, t, yr, c*(1-t)/t


def finalize(mom, src, y, t, yr, lam, c, mean, a):
    """Moments (flattened over draws) -> v* (B, 30), s* (B, 30) or None, floor_v (B,), floor_s (B,) or None (sums over
    coordinates, normalised units)."""
    B = len(y)
    Ex = np.zeros((B, D)); Ex[:, :a] = mom['m']                       # E[X_raw] (off-span coordinates are 0)
    Exn = (Ex-mean)/c
    vstar = (Exn-y)/(1-t)[:, None]
    dm = mom['m']-yr[:, :a]
    trcov = np.maximum(mom['v2']-(dm*dm).sum(1), 0.0)
    floor_v = trcov/c**2/(1-t)**2
    if not src.has_score:
        return vstar, None, floor_v, None
    sstar = np.zeros((B, D))
    sstar[:, :a] = -mom['g1']/lam[:, None]
    sstar[:, a:] = yr[:, a:]*mom['g0'][:, None]/lam[:, None]
    floor_s = np.maximum(mom['g2']/lam**2-(sstar*sstar).sum(1), 0.0)
    return vstar, sstar, floor_v, floor_s


def s2_matched(src, d):
    """Slice variance s_d^2 = c^2 M(d+1) / (d M(d-1)), M(j) = int_0^inf r^j f(r / c) dr, c = unit_variance_scale
    (BOARD 4k / tail_characteristic_small_lambda.py); ball: f = 1{r <= 1}."""
    c2, b, nu = src.s**2, src.beta, src.nu
    if src.ball:
        return c2/(d+2)
    if src.finite:
        lB = lambda p, q: math.lgamma(p)+math.lgamma(q)-math.lgamma(p+q)   # noqa: E731
        return c2*nu**(2/b)*math.exp(lB((d+2)/b, (nu+D-d-2)/b)-lB(d/b, (nu+D-d)/b))/d
    return c2*b**(2/b)*math.exp(math.lgamma((d+2)/b)-math.lgamma(d/b))/d
