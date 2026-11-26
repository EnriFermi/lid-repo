"""Per-pixel prior posterior under every noise law of the Arrows beta x nu grid (2026-11-22, second part).

Setting. Readout coordinates u = y/t = X + lam Z, lam = (1-t)/t. Prior pi(x) = prod_i pi_i(x_i), pi_i = (1-p_i) delta(z0_i)
+ p_i N(mu_i, sig_i^2) (models.pixel_mixture.PixelMixturePrior, fit images). Noise Z radial with density prop. to
k(|z|^2), unit coordinate variance (models.native_gent): Gaussian, Student (beta = 2), generalized t (beta > 2), ball.
Score of the noise law: psi(z) = -grad log k = kappa(|z|^2) z, kappa(r2) = -2 d log k / d r2 (kappa = 1 for the Gaussian).

Exact posterior: p(x | u) prop. to pi(x) k(Q(x)/lam^2), Q(x) = |u - x|^2. All pixels interact through the single scalar Q.
Tilted product measure: pi_tau(x) prop. to pi(x) exp(-tau Q(x) / (2 lam^2)) = per-pixel posterior with Gaussian noise of
variance v = lam^2/tau (the current formula with lam^2 -> lam^2/tau). Mean-field rule (Laplace in Q, equivalence of
ensembles): tau* solves  tau = kappa(qbar(tau)/lam^2),  qbar(tau) = E_{X ~ pi_tau}[Q(X)];  for the ball (k = 1{r2 <= D+2})
qbar(tau*) = lam^2 (D + 2), tau* >= 0. Then
    m = E[X | u]          ~ E_{pi_tau*}[X]                 (per pixel, closed form)
    E[Z | u]  = (u - m)/lam                                (exact identity, any noise law)
    E[psi(Z) | u] ~ tau* (u - m)/lam                       (kappa at the posterior radius)
    gate = occ_tau* + (1 - occ_tau*) v*/(1 + v*),  v* = lam^2/tau*
Gaussian: kappa = 1, so tau* = 1 and everything equals common.pixel_posterior / common.Head(precond='pixel').
Errors are O(1/n_eff), n_eff = number of pixels whose posterior is not degenerate (checked in test_posterior.py).
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import torch

import common as C

C.frozen_path()
from models.native_gent import unit_variance_scale  # noqa: E402

ETA_LO, ETA_HI, N_GRID, N_NEWTON = -12.0, 16.0, 20, 6


def shape(v):
    return math.inf if str(v) == 'inf' else float(v)


class Family:
    """Noise law in D dimensions with the unit-variance scaling of models.native_gent."""

    def __init__(self, beta, nu, D=3072):
        self.beta, self.nu, self.D = shape(beta), shape(nu), int(D)
        self.gauss = self.beta == 2 and math.isinf(self.nu)
        self.ball = math.isinf(self.beta)
        self.c2 = unit_variance_scale(self.D, self.beta, self.nu)**2
        self.name = f'b{beta}_n{nu}'

    def log_k(self, r2):
        """log of the radial profile at |z|^2 = r2 (unit-variance coordinates), up to a constant."""
        rho2 = r2/self.c2
        if self.ball:
            return torch.where(rho2 <= 1, torch.zeros_like(r2), torch.full_like(r2, -math.inf))
        if math.isinf(self.nu):
            return -rho2**(self.beta/2)/self.beta
        return -(self.nu+self.D)/self.beta*torch.log1p(rho2**(self.beta/2)/self.nu)

    def log_kappa(self, r2):
        rho2 = r2/self.c2
        lc2 = math.log(self.c2)
        if self.gauss:
            return torch.zeros_like(r2)
        if math.isinf(self.nu):
            return (self.beta-2)/2*torch.log(rho2)-lc2
        return math.log(self.nu+self.D)+(self.beta-2)/2*torch.log(rho2)-torch.log(self.nu+rho2**(self.beta/2))-lc2

    def dlog_kappa(self, r2):
        """d log kappa / d r2."""
        if self.gauss:
            return torch.zeros_like(r2)
        if math.isinf(self.nu):
            return (self.beta-2)/(2*r2)
        rb = (r2/self.c2)**(self.beta/2)
        return (self.beta-2)/(2*r2)-(self.beta/2)*rb/(r2*(self.nu+rb))

    def kappa(self, r2):
        return torch.exp(self.log_kappa(r2))


def sub_prior(prior, idx):
    return SimpleNamespace(zero=prior.zero[idx], probability=prior.probability[idx],
                           positive_mean=prior.positive_mean[idx], positive_variance=prior.positive_variance[idx])


def tilt_moments(prior, u, v):
    """Per-sample sums over pixels under pi_tau with noise variance v (broadcast over u's leading dims, last dim = pixels):
    qbar = E[Q], var = Var[Q]."""
    total = prior.positive_variance+v
    odds = (prior.probability.log()-torch.log1p(-prior.probability)+.5*(v.log()-total.log())
            + (u-prior.zero).square()/(2*v)-(u-prior.positive_mean).square()/(2*total))
    occ = odds.sigmoid()
    gain = prior.positive_variance/total
    pos = prior.positive_mean+gain*(u-prior.positive_mean)
    d0 = (u-prior.zero).square(); d1 = (u-pos).square(); pv = gain*v
    a2 = d1+pv
    e2 = (1-occ)*d0+occ*a2
    var = occ*(4*d1*pv+2*pv.square())+occ*(1-occ)*(a2-d0).square()
    return e2.sum(-1), var.sum(-1)


def _F(fam, qbar, var, lam2, eta):
    """Root function, increasing in eta = log tau, and its eta-derivative."""
    tau = eta.exp()
    if fam.ball:
        F = math.log(fam.D+2)+lam2.log()-qbar.log()
        dF = tau*var/(2*lam2*qbar)
    else:
        r2 = qbar/lam2
        F = eta-fam.log_kappa(r2)
        dF = 1+fam.dlog_kappa(r2)*tau*var/(2*lam2.square())
    return F, dF.clamp_min(1e-3)


def solve_eta(prior, fam, u, lam, n_grid=N_GRID, n_newton=N_NEWTON, lo=ETA_LO, hi=ETA_HI):
    """eta* = log tau* per sample. u (n, D), lam (n, 1). Fixed work (CUDA-graph safe); the returned eta carries the
    implicit-function derivative -F_u/F_eta (one last Newton step from a detached iterate)."""
    lam2 = lam.square()                                                    # (n, 1)
    with torch.no_grad():
        ud, l2 = u.detach(), lam2.detach()
        grid = torch.linspace(lo, hi, n_grid, device=u.device, dtype=u.dtype)
        q, va = tilt_moments(prior, ud[:, None, :], (l2*torch.exp(-grid))[:, :, None])   # (n, G): bracket the root
        Fg = _F(fam, q, va, l2, grid[None])[0]                             # of the increasing F
        j = (Fg < 0).sum(1)                                                # first index with F >= 0
        jl = (j-1).clamp(0, n_grid-1); jh = j.clamp(0, n_grid-1)
        a, b = grid[jl], grid[jh]
        Fa, Fb = Fg.gather(1, jl[:, None])[:, 0], Fg.gather(1, jh[:, None])[:, 0]
        inside = (j > 0) & (j < n_grid)
        eta = torch.where(inside, a+(b-a)*Fa.abs()/(Fa.abs()+Fb.abs()).clamp_min(1e-30), torch.where(j == 0, a, b))
        for _ in range(n_newton):
            q, va = tilt_moments(prior, ud, l2*torch.exp(-eta)[:, None])
            F, dF = _F(fam, q, va, l2[:, 0], eta)
            a = torch.where(inside & (F < 0), eta, a); b = torch.where(inside & (F >= 0), eta, b)
            nxt = eta-F/dF
            bad = (nxt < a) | (nxt > b)
            eta = torch.where(inside, torch.where(bad, (a+b)/2, nxt), eta)
        eta = eta.detach(); inside = inside.detach()
    q, va = tilt_moments(prior, u, lam2*torch.exp(-eta)[:, None])
    F, dF = _F(fam, q, va, lam2[:, 0], eta)
    return torch.where(inside, eta-F/dF.detach(), eta+0*F)


def analytic(prior, fam, u, lam, force_solver=False):
    """Analytic parts at flattened readout coordinates u (n, D), lam (n, 1):
    returns m = E[X | u], s_hat = E[psi(Z) | u], gate, tau (n, 1)."""
    if fam.gauss and not force_solver:
        m, gate = C.pixel_posterior(prior, u, lam)
        tau = torch.ones_like(lam)
        return m, (u-m)/lam, gate, tau
    eta = solve_eta(prior, fam, u, lam)[:, None]
    lam_eff = lam*torch.exp(-eta/2)
    m, gate = C.pixel_posterior(prior, u, lam_eff)
    tau = torch.exp(eta)
    return m, tau*((u-m)/lam), gate, tau
