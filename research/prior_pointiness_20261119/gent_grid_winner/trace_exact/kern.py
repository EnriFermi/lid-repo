"""Shared pieces of the exact Jacobian-trace computation for the generalized-t sources (trace_exact/).

Noise law of a source (beta, nu) in D = 30: Z = s R U, density k(z) = f(|z| / s) with
    f(r) = (1 + r**beta / nu) ** (-(nu + D) / beta)      (finite nu)
    f(r) = exp(-r**beta / beta)                          (nu = inf)
and s = models.native_gent.unit_variance_scale(30, beta, nu) (unit coordinate variance).
models.native_gent.kernel_score returns psi(z) = -grad log k(z) = z * gamma(|z|) with
    gamma(|z|) = (nu + D) r**(beta - 2) / (nu + r**beta) / s**2   (finite nu),   r**(beta - 2) / s**2 (nu = inf),  r = |z| / s.

Exact trace.  Observation Y = X + lam Z (raw coefficients, lam = lam_protocol * normalisation scale), posterior
p(x | y) proportional to p_data(x) k((y - x) / lam).  With D_vec = X - y and Z = -D_vec / lam,
    d E[X | Y = y] / dy = Cov_{X ~ p(.|y)}(X, grad_y log k((y - X) / lam)) = -(1/lam) Cov_{X ~ p(.|y)}(X, psi(Z)),
    trace T = (1/lam^2) [ E_{X ~ p(.|y)}[|D_vec|^2 gamma] - E_{X ~ p(.|y)}[D_vec] . E_{X ~ p(.|y)}[D_vec gamma] ],
gamma evaluated at |Z| = |D_vec| / lam.  Gaussian: gamma = 1, T = tr Cov_{X ~ p(.|y)}(X) / lam^2 (Tweedie).

When p_data lives on a d-dimensional subspace (the tasks here; trace points have exactly zero coordinates outside it),
the posterior uses k restricted to that subspace, i.e. the law of the first d coordinates of Z GIVEN that the others are
0 (density proportional to f(|z_a| / s) on R^d), NOT the marginal of the first d coordinates (the two coincide only for
the Gaussian).  Its radius: R'^beta / nu ~ BetaPrime(d / beta, (nu + D - d) / beta), nu = inf: R'^beta / beta ~
Gamma(d / beta).  Coordinates outside the subspace contribute 0 to the trace (q_i is identically 0 there).
"""
import math
import sys
from pathlib import Path

import numpy as np
import torch

CODE = Path('/home/coder/project/lid-repo/worktrees/lid-gent-flow-20261120')
GRID = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(GRID))
from models.native_gent import unit_variance_scale, kernel_score   # noqa: E402
from safe_noise import _gamma                                       # noqa: E402

D = 30
BETAS = ['2', '3', '4', '8']
NUS = ['2.5', '3', '5', '10', '30', 'inf']
TASKS = ['e1__e1_spiral_pca__coefficients', 'e2__e2_uniform_pca__coefficients', 'e6__e6_exp_pca__coefficients',
         'e7__e7_crescent_moon_radius3.0__coefficients', 'e8__e8_gaussian4_pca__coefficients',
         'e8__e8_spaghetti_pca__coefficients', 'e8__e8_sphere4_pca__coefficients']
SHORT = dict(zip(TASKS, ['spiral', 'uniform', 'exp', 'crescent', 'gaussian4', 'spaghetti', 'sphere4']))
SCALE = {'e1__e1_spiral_pca__coefficients': 0.018260465934872627, 'e2__e2_uniform_pca__coefficients': 1.4147205352783203,
         'e6__e6_exp_pca__coefficients': 0.44281288981437683, 'e7__e7_crescent_moon_radius3.0__coefficients': 0.5523034334182739,
         'e8__e8_gaussian4_pca__coefficients': 0.8042146563529968, 'e8__e8_spaghetti_pca__coefficients': 0.5773063898086548,
         'e8__e8_sphere4_pca__coefficients': 0.8278189301490784}   # checkpoint normalization['scale'], equal in grid and pilot
N_POINTS = 256


class Source:
    def __init__(self, beta, nu):
        self.tag = f'b{beta}_n{nu}'
        self.beta, self.nu = float(beta), float(nu)
        self.finite = not math.isinf(self.nu)
        self.s = unit_variance_scale(D, self.beta, self.nu)
        self.gaussian = self.beta == 2 and not self.finite
        self.z_cut = self.z_at_nats(60.0)     # |z| where f drops by e^-60 from f(0)
        self.z_one = self.z_at_nats(1.0)      # |z| where f drops by e^-1

    def z_at_nats(self, nats):
        b, n = self.beta, self.nu
        rb = n*math.expm1(nats*b/(n+D)) if self.finite else nats*b
        return self.s*rb**(1/b)

    def logf_z2(self, z2):
        """log f(|z| / s) from |z|^2 (torch, float64)."""
        rb = (z2/self.s**2)**(self.beta/2)
        if self.finite:
            return -(self.nu+D)/self.beta*torch.log1p(rb/self.nu)
        return -rb/self.beta

    def gamma_z2(self, z2):
        """gamma(|z|) with psi(z) = z gamma(|z|) (models.native_gent.kernel_score convention)."""
        r2 = z2/self.s**2
        if self.beta == 2:
            rpow = torch.ones_like(r2)
        else:
            rpow = r2**((self.beta-2)/2)
        if self.finite:
            return (self.nu+D)*rpow/(self.nu+r2**(self.beta/2))/self.s**2
        return rpow/self.s**2

    def sample_restricted(self, n, d, device, generator):
        """n draws of the d-dim restricted kernel (density proportional to f(|z| / s) on R^d), float64."""
        g = torch.randn(n, d, device=device, dtype=torch.float64, generator=generator)
        u = g/g.norm(dim=1, keepdim=True)
        g1 = _gamma(d/self.beta, n, device, generator)
        if self.finite:
            g2 = _gamma((self.nu+D-d)/self.beta, n, device, generator)
            rb = self.nu*g1/g2
        else:
            rb = self.beta*g1
        return u*(self.s*rb**(1/self.beta))[:, None]

    def log_density_restricted(self, z2, d):
        """normalised log density of the d-dim restricted kernel at |z|^2 (for mixture proposals)."""
        b, n, s = self.beta, self.nu, self.s
        # int_{R^d} f(|z|/s) dz = s^d * area(S^{d-1}) * int_0^inf r^{d-1} f(r) dr
        log_area = math.log(2)+(d/2)*math.log(math.pi)-math.lgamma(d/2)
        if self.finite:
            a, c = d/b, (n+D-d)/b      # int r^{d-1}(1+r^b/n)^{-(a+c)} dr = n^{d/b}/b * B(a, c)
            log_rad = (d/b)*math.log(n)-math.log(b)+math.lgamma(a)+math.lgamma(c)-math.lgamma(a+c)
        else:
            log_rad = (d/b-1)*math.log(b)+math.lgamma(d/b)   # int r^{d-1} e^{-r^b/b} dr = b^{d/b-1} Gamma(d/b)
        return self.logf_z2(z2)-(d*math.log(s)+log_area+log_rad)


def sources(include_gaussian=True):
    out = [Source(b, n) for b in BETAS for n in NUS]
    return [s for s in out if include_gaussian or not s.gaussian]


def gaussian_source():
    return Source('2', 'inf')


def load_points(task):
    ref = np.load(GRID/'ref/trace_reference.npz')
    x = np.asarray(ref[f'{task}__x'], dtype=np.float64)
    lam = np.asarray(ref[f'{task}__lam'], dtype=np.float64)
    tref = np.asarray(ref[f'{task}__Tref'], dtype=np.float64)
    return x, lam, lam*SCALE[task], tref


def check_kernel_conventions(dev='cpu'):
    """gamma matches models.native_gent.kernel_score (psi = z gamma); restricted log density integrates to 1."""
    torch.manual_seed(0)
    z = torch.randn(64, D, dtype=torch.float64)*1.7
    for src in sources():
        if src.gaussian:
            continue
        psi = kernel_score(z, src.beta, src.nu)
        mine = z*src.gamma_z2((z*z).sum(1))[:, None]
        assert torch.allclose(psi, mine, rtol=1e-10, atol=1e-12), src.tag
        # psi = -grad log f(|z|/s)
        zz = z.clone().requires_grad_(True)
        lf = src.logf_z2((zz*zz).sum(1)).sum()
        g, = torch.autograd.grad(lf, zz)
        assert torch.allclose(-g, mine, rtol=1e-8, atol=1e-10), src.tag
    return True
