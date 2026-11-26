"""Shared numerical helpers for the density-slope checks (CPU only, numpy/scipy).

Conventions used by every script in this folder
------------------------------------------------
* Data: a probability measure mu on R^D, query point x (always the origin here).
* Additive noise: Y = X + eps * Z, Z ~ K independent of X.
* K-weighted mass:   phi_K(eps) = integral of K((x - u)/eps) mu(du) = eps^D * rho_eps(x).
* Density readout:   R_dens(eps) = D + eps d/d eps log rho_eps(x) = eps phi_K'(eps) / phi_K(eps).
* Radial (scale) derivative of the kernel:  LamK(z) = -z . grad K(z) = -d/da K(a z) at a = 1,
  so that eps d/d eps K((x-u)/eps) = LamK((x-u)/eps) for every fixed data point u.

All integrals over data that live on a curve u(t) are computed by Gauss-Legendre
quadrature on panels that are equally spaced in log t, which resolves both
log-periodic structure and kernels evaluated at t/eps.
"""
from __future__ import annotations

import numpy as np

_GL_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def gl(n: int):
    if n not in _GL_CACHE:
        _GL_CACHE[n] = np.polynomial.legendre.leggauss(n)
    return _GL_CACHE[n]


def log_panel_nodes(a: float, b: float, per_decade: int = 60, n: int = 20):
    """Nodes and weights for integral_a^b f(t) dt with panels uniform in log t (0 < a < b)."""
    decades = np.log10(b / a)
    m = max(2, int(np.ceil(decades * per_decade)))
    edges = np.exp(np.linspace(np.log(a), np.log(b), m + 1))
    xg, wg = gl(n)
    lo, hi = edges[:-1], edges[1:]
    half = 0.5 * (hi - lo)
    mid = 0.5 * (hi + lo)
    t = (mid[:, None] + half[:, None] * xg[None, :]).ravel()
    w = (half[:, None] * wg[None, :]).ravel()
    return t, w


def lin_panel_nodes(a: float, b: float, m: int = 200, n: int = 20):
    edges = np.linspace(a, b, m + 1)
    xg, wg = gl(n)
    lo, hi = edges[:-1], edges[1:]
    half = 0.5 * (hi - lo)
    mid = 0.5 * (hi + lo)
    t = (mid[:, None] + half[:, None] * xg[None, :]).ravel()
    w = (half[:, None] * wg[None, :]).ravel()
    return t, w


# ----------------------------------------------------------------------------
# Kernels on R^D given as (K, LamK) pairs; z has shape (..., D). Normalising
# constants are omitted because the readout is a ratio.
# ----------------------------------------------------------------------------

def k_gauss():
    def K(z):
        return np.exp(-0.5 * np.sum(z * z, axis=-1))

    def Lam(z):
        r2 = np.sum(z * z, axis=-1)
        return r2 * np.exp(-0.5 * r2)

    return K, Lam


def k_aniso_gauss(sig):
    sig = np.asarray(sig, dtype=float)

    def K(z):
        return np.exp(-0.5 * np.sum((z / sig) ** 2, axis=-1))

    def Lam(z):
        q = np.sum((z / sig) ** 2, axis=-1)
        return q * np.exp(-0.5 * q)

    return K, Lam


def k_radial_laplace():
    def K(z):
        return np.exp(-np.sqrt(np.sum(z * z, axis=-1)))

    def Lam(z):
        r = np.sqrt(np.sum(z * z, axis=-1))
        return r * np.exp(-r)

    return K, Lam


def k_product_laplace():
    def K(z):
        return np.exp(-np.sum(np.abs(z), axis=-1))

    def Lam(z):
        r = np.sum(np.abs(z), axis=-1)
        return r * np.exp(-r)

    return K, Lam


def k_product_logistic():
    def K(z):
        return np.prod(0.25 / np.cosh(0.5 * z) ** 2, axis=-1)

    def Lam(z):
        return np.sum(z * np.tanh(0.5 * z), axis=-1) * K(z)

    return K, Lam


def k_radial_student(nu: float, D: int):
    def K(z):
        r2 = np.sum(z * z, axis=-1)
        return (1.0 + r2 / nu) ** (-(nu + D) / 2.0)

    def Lam(z):
        r2 = np.sum(z * z, axis=-1)
        return (nu + D) * r2 / (nu + r2) * (1.0 + r2 / nu) ** (-(nu + D) / 2.0)

    return K, Lam


def k_triangular():
    def K(z):
        r = np.sqrt(np.sum(z * z, axis=-1))
        return np.clip(1.0 - r, 0.0, None)

    def Lam(z):
        r = np.sqrt(np.sum(z * z, axis=-1))
        return np.where(r < 1.0, r, 0.0)

    return K, Lam


def k_epanechnikov():
    def K(z):
        r2 = np.sum(z * z, axis=-1)
        return np.clip(1.0 - r2, 0.0, None)

    def Lam(z):
        r2 = np.sum(z * z, axis=-1)
        return np.where(r2 < 1.0, 2.0 * r2, 0.0)

    return K, Lam


# ----------------------------------------------------------------------------
# Readout for data on a curve
# ----------------------------------------------------------------------------

def curve_readout(K, Lam, u, p, eps, t_lo=1e-14, t_hi=1.0, sides=(+1,), s_cut=None,
                  per_decade=60, n=20, hi_side=None):
    """R_dens(eps) for X = u(T), T with (unnormalised) density p on (0,t_hi) and/or (-t_hi,0).

    u : callable t -> array (..., D);  p : callable t -> array (...,)
    sides : (+1,) for t in (0,t_hi); (+1,-1) for both signs of t.
    s_cut : if given, only t <= s_cut*eps is integrated (kernels with negligible tails).
    hi_side : optional dict {+1: t_plus, -1: t_minus} of exact upper limits in |t|.
    Returns (phi, psi, psi/phi) with phi = integral K(-u/eps) p dt, psi = integral LamK(-u/eps) p dt.
    """
    hi = t_hi if s_cut is None else min(t_hi, s_cut * eps)
    phi = 0.0
    psi = 0.0
    for sg in sides:
        # hi_side: optional dict side -> exact upper limit in |t| (used for kernels with compact
        # support, so that the panel boundary sits exactly on the edge of the support)
        hi_s = hi if hi_side is None else hi_side[sg]
        t, w = log_panel_nodes(t_lo * min(eps, 1.0), hi_s, per_decade, n)
        tt = sg * t
        z = -u(tt) / eps
        pw = p(tt) * w
        phi += np.sum(K(z) * pw)
        psi += np.sum(Lam(z) * pw)
    return phi, psi, psi / phi


def fd_elasticity(logphi, eps, h=1e-4):
    """Central difference of log phi with respect to log eps (Richardson, error O(h^4))."""
    f = lambda hh: (logphi(eps * np.exp(hh)) - logphi(eps * np.exp(-hh))) / (2 * hh)
    return (4.0 * f(h) - f(2 * h)) / 3.0
