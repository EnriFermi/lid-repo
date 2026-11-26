"""Density readout for named kernels on smooth-manifold data (exact quadrature, CPU).

Question: on data that satisfy the hypotheses of Leung et al. (smooth manifold, density
continuous and positive at the query), does R_dens(eps) = D + eps d/d eps log rho_eps(x)
tend to d for smooth kernels, kink kernels and jump kernels alike?

Data set 1 (d = 1, D = 2): X = Rot(0.4 rad) (T, T^2), T in (-1, 1) with density
    proportional to 1 + 0.6 T; query x = 0. The rotation makes the tangent line generic
    with respect to the coordinate axes (matters for cube / product kernels).
Data set 2 (d = 2, D = 3): a cap of the unit sphere, chart F(v) = (v1, v2, sqrt(1-|v|^2) - 1),
    |v| < 0.9, density proportional to 1 + 0.5 v1 + 0.3 v2 with respect to surface area,
    rotated by a fixed generic rotation; query x = F(0) = 0.

Smooth / kink kernels: phi(eps) = integral K((x-u)/eps) mu(du) and
    psi(eps) = integral LamK((x-u)/eps) mu(du), LamK = -z . grad K;  R_dens = psi/phi.
Jump kernels (indicator of a set E): phi(eps) = mu(x - eps E), computed by locating the
    crossings of the boundary of E along the curve (set 1) or along chart rays (set 2);
    R_dens = d log phi / d log eps by a centred difference with Richardson extrapolation.
"""
import json
import numpy as np
from scipy.optimize import brentq
from common import (curve_readout, k_gauss, k_aniso_gauss, k_radial_laplace, k_product_laplace,
                    k_product_logistic, k_radial_student, k_triangular, k_epanechnikov, gl,
                    log_panel_nodes, fd_elasticity)

out = {}
EPS_LIST = [1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 1e-4, 1e-5]

# ------------------------------------------------------------------ data set 1
al = 0.4
ROT = np.array([[np.cos(al), -np.sin(al)], [np.sin(al), np.cos(al)]])


def u1(t):
    base = np.stack([t, t * t], axis=-1)
    return base @ ROT.T


p1 = lambda t: 1.0 + 0.6 * t
P1 = lambda t: t + 0.3 * t * t  # antiderivative of p1

smooth = {
    "gaussian": (k_gauss(), 40.0),
    "gaussian_aniso(1,0.3)": (k_aniso_gauss([1.0, 0.3]), 40.0),
    "radial_laplace(kink at 0)": (k_radial_laplace(), 300.0),
    "product_laplace(kinks on axes)": (k_product_laplace(), 300.0),
    "product_logistic": (k_product_logistic(), 300.0),
    "radial_student_nu1(heavy tail)": (k_radial_student(1.0, 2), None),
    "triangular(kink at edge)": (k_triangular(), 1.6),
    "epanechnikov(kink at edge)": (k_epanechnikov(), 1.6),
}
res1 = {}


def support_edge(eps):
    """|t| on each side of 0 at which |u1(t)| = eps (edge of a kernel supported in the unit ball)."""
    f = lambda t: float(np.sqrt(np.sum(u1(np.array([t])) ** 2)) - eps)
    return {+1: brentq(f, 1e-300, 2 * eps, xtol=1e-300, rtol=1e-15),
            -1: -brentq(f, -2 * eps, -1e-300, xtol=1e-300, rtol=1e-15)}


for name, ((K, Lam), scut) in smooth.items():
    compact = "edge" in name
    res1[name] = [float(curve_readout(K, Lam, u1, p1, e, sides=(+1, -1), s_cut=scut,
                                      per_decade=80, n=24,
                                      hi_side=support_edge(e) if compact else None)[2])
                  for e in EPS_LIST]


def set_mass_curve(sdf, eps, tmax=1.0, ngrid=20001):
    """mu(x - eps E) for E = {sdf < 0}: integrate p1 over {t : sdf(-u1(t)/eps) < 0}."""
    f = lambda t: float(sdf(-u1(np.array([t])) / eps)[0])
    # grid dense around |t| ~ eps (log spaced on both sides)
    g = np.exp(np.linspace(np.log(eps) - 12.0, np.log(min(tmax, 50 * eps)), ngrid))
    grid = np.concatenate([-g[::-1], g])
    vals = sdf(-u1(grid) / eps)
    mass = 0.0
    inside = vals < 0
    # the gap (-g[0], g[0]) around t = 0: classify by the value at 0
    for i in range(len(grid) - 1):
        a, b = grid[i], grid[i + 1]
        ia, ib = inside[i], inside[i + 1]
        if ia and ib:
            mass += P1(b) - P1(a)
        elif ia != ib:
            c = brentq(f, a, b, xtol=1e-15 * max(abs(a), abs(b)), rtol=1e-14)
            mass += (P1(c) - P1(a)) if ia else (P1(b) - P1(c))
    return mass


c_in = np.array([0.5, 0.2])
c_out = np.array([1.5, 0.3])
jump = {
    "uniform_ball": lambda z: np.sqrt(np.sum(z * z, -1)) - 1.0,
    "uniform_cube": lambda z: np.max(np.abs(z), -1) - 1.0,
    "uniform_l1_ball": lambda z: np.sum(np.abs(z), -1) - 1.0,
    "uniform_ellipse(1,0.3)": lambda z: np.sqrt(z[..., 0] ** 2 + (z[..., 1] / 0.3) ** 2) - 1.0,
    "off-centre ball c=(0.5,0.2), origin inside": lambda z: np.sqrt(np.sum((z - c_in) ** 2, -1)) - 1.0,
    "off-centre ball c=(1.5,0.3), origin outside": lambda z: np.sqrt(np.sum((z - c_out) ** 2, -1)) - 1.0,
}
for name, sdf in jump.items():
    vals = []
    for e in EPS_LIST:
        lp = lambda ee: np.log(set_mass_curve(sdf, ee))
        vals.append(float(fd_elasticity(lp, e, h=2e-3)))
    res1[name + " [jump]"] = vals
out["set1_curve_d1_D2"] = {"eps": EPS_LIST, "R_dens": res1}

# ------------------------------------------------------------------ data set 2
rng = np.random.default_rng(0)
Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
if np.linalg.det(Q) < 0:
    Q[:, 0] *= -1
VMAX = 0.9


def chart(s, a):
    v1, v2 = s * np.cos(a), s * np.sin(a)
    w = np.sqrt(1.0 - s * s)
    F = np.stack([v1, v2, w - 1.0], axis=-1) @ Q.T
    dens = (1.0 + 0.5 * v1 + 0.3 * v2) / w  # q * area factor (with respect to dv)
    return F, dens


def sphere_readout(K, Lam, eps, s_cut, na=1024, per_decade=40, n=16):
    if isinstance(s_cut, str):
        # kernel supported in the unit ball: on the sphere |F(s,a)| = eps exactly at
        # s = eps*sqrt(1 - eps^2/4) for every angle, so the panels end on the support edge
        hi = eps * np.sqrt(1.0 - 0.25 * eps * eps)
    else:
        hi = VMAX if s_cut is None else min(VMAX, s_cut * eps)
    s, ws = log_panel_nodes(1e-9 * eps, hi, per_decade, n)
    a = (np.arange(na) + 0.5) * 2 * np.pi / na
    S, A = np.meshgrid(s, a, indexing="ij")
    F, dens = chart(S, A)
    w = ws[:, None] * (2 * np.pi / na) * S * dens
    z = -F / eps
    return float(np.sum(Lam(z) * w) / np.sum(K(z) * w))


smooth3 = {
    "gaussian": (k_gauss(), 30.0),
    "gaussian_aniso(1,0.5,0.25)": (k_aniso_gauss([1.0, 0.5, 0.25]), 30.0),
    "radial_laplace(kink at 0)": (k_radial_laplace(), 200.0),
    "product_laplace(kinks on planes)": (k_product_laplace(), 200.0),
    "product_logistic": (k_product_logistic(), 200.0),
    "radial_student_nu1(heavy tail)": (k_radial_student(1.0, 3), None),
    "epanechnikov(kink at edge)": (k_epanechnikov(), "edge"),
}
EPS3 = [1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 1e-4]
res2 = {}
for name, ((K, Lam), scut) in smooth3.items():
    res2[name] = [sphere_readout(K, Lam, e, scut) for e in EPS3]


def set_mass_sphere(sdf, eps, na=2880, nr=600, ngl=12):
    """mu(x - eps E) by ray-wise crossing search in chart polar coordinates."""
    a = (np.arange(na) + 0.5) * 2 * np.pi / na
    # radial grid (log spaced) covering s in [eps*1e-4, min(VMAX, 30 eps)]
    s = np.exp(np.linspace(np.log(eps) - 9.0, np.log(min(VMAX, 30 * eps)), nr))
    S, A = np.meshgrid(s, a, indexing="ij")
    F, _ = chart(S, A)
    val = sdf(-F / eps)  # shape (nr, na)
    inside = val < 0
    xg, wg = gl(ngl)
    total = 0.0

    def seg_int(lo, hi, aa):
        # integral over s in [lo,hi] of dens * s ds for arrays lo,hi,aa
        mid, half = 0.5 * (hi + lo), 0.5 * (hi - lo)
        ss = mid[:, None] + half[:, None] * xg[None, :]
        _, dens = chart(ss, aa[:, None])
        return np.sum(dens * ss * wg[None, :], axis=1) * half

    # the innermost disc s < s[0]: inside iff the first sample is inside (sdf continuous near 0)
    in0 = inside[0]
    total += np.sum(seg_int(np.zeros(na)[in0], np.full(na, s[0])[in0], a[in0]))
    for i in range(nr - 1):
        ia, ib = inside[i], inside[i + 1]
        both = ia & ib
        if both.any():
            total += np.sum(seg_int(np.full(na, s[i])[both], np.full(na, s[i + 1])[both], a[both]))
        cross = ia ^ ib
        if cross.any():
            aa = a[cross]
            lo = np.full(aa.shape, s[i])
            hi = np.full(aa.shape, s[i + 1])
            flo = val[i][cross]
            for _ in range(60):  # vectorised bisection
                mid = 0.5 * (lo + hi)
                Fm, _ = chart(mid, aa)
                fm = sdf(-Fm / eps)
                same = np.sign(fm) == np.sign(flo)
                lo = np.where(same, mid, lo)
                hi = np.where(same, hi, mid)
            root = 0.5 * (lo + hi)
            was_in = ia[cross]
            a_lo = np.where(was_in, s[i], root)
            a_hi = np.where(was_in, root, s[i + 1])
            total += np.sum(seg_int(a_lo, a_hi, aa))
    return total * (2 * np.pi / na)


c3_in = np.array([0.4, 0.2, -0.3])
# a centre whose ball does not contain the origin but is hit by the tangent plane:
# take a tangent direction (first chart axis mapped by Q) times 1.5 plus a small normal offset
c3_out = 1.5 * Q[:, 0] + 0.3 * Q[:, 2]
jump3 = {
    "uniform_ball": lambda z: np.sqrt(np.sum(z * z, -1)) - 1.0,
    "uniform_cube": lambda z: np.max(np.abs(z), -1) - 1.0,
    "off-centre ball, origin inside": lambda z: np.sqrt(np.sum((z - c3_in) ** 2, -1)) - 1.0,
    "off-centre ball, origin outside": lambda z: np.sqrt(np.sum((z - c3_out) ** 2, -1)) - 1.0,
}
EPS3J = [1e-1, 3e-2, 1e-2, 3e-3, 1e-3]
for name, sdf in jump3.items():
    vals = []
    for e in EPS3J:
        lp = lambda ee: np.log(set_mass_sphere(sdf, ee))
        vals.append(float(fd_elasticity(lp, e, h=2e-2)))
    res2[name + " [jump]"] = vals
out["set2_sphere_cap_d2_D3"] = {"eps_smooth": EPS3, "eps_jump": EPS3J, "R_dens": res2}

print(json.dumps(out, indent=1))
with open("ex1_results.json", "w") as f:
    json.dump(out, f, indent=1)
