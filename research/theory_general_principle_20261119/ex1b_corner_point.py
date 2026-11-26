"""Density readout at a non-manifold point: a corner where two curved arms meet (d = 1, D = 2).

Data: with probability 0.6, X = (T, T^2); with probability 0.4, X = Rot(1.1 rad)(T, -0.5 T^2);
T ~ density proportional to 1 + 0.5 T on (0, 1). Query x = 0 is the common end point.
The tangent measure is 0.6*(length on a ray) + 0.4*(length on another ray): homogeneous of
degree 1, not flat, not symmetric. The "C^1 polar chart" proposition of theorem.tex
(prop:polar, cor:uniform) predicts R_dens -> 1 for smooth, kink and jump kernels alike.
"""
import json
import numpy as np
from scipy.optimize import brentq
from common import (k_gauss, k_aniso_gauss, k_product_logistic, k_product_laplace,
                    log_panel_nodes, fd_elasticity)

c, s = np.cos(1.1), np.sin(1.1)
arms = [(0.6, lambda t: np.stack([t, t * t], -1)),
        (0.4, lambda t: np.stack([c * t + s * 0.5 * t * t, s * t - c * 0.5 * t * t], -1))]
p = lambda t: (1 + 0.5 * t) / 1.25
P = lambda t: (t + 0.25 * t * t) / 1.25


def smooth_readout(K, Lam, eps, scut):
    t, w = log_panel_nodes(1e-14 * eps, min(1.0, scut * eps), 80, 24)
    num = den = 0.0
    for wt, u in arms:
        z = -u(t) / eps
        num += wt * np.sum(Lam(z) * p(t) * w)
        den += wt * np.sum(K(z) * p(t) * w)
    return num / den


def set_mass(sdf, eps):
    tot = 0.0
    g = np.exp(np.linspace(np.log(eps) - 12.0, np.log(min(1.0, 50 * eps)), 20001))
    for wt, u in arms:
        f = lambda t: float(sdf(-u(np.array([t])) / eps)[0])
        vals = sdf(-u(g) / eps)
        inside = vals < 0
        m = P(g[0]) if inside[0] else 0.0
        for i in range(len(g) - 1):
            a, b = g[i], g[i + 1]
            if inside[i] and inside[i + 1]:
                m += P(b) - P(a)
            elif inside[i] != inside[i + 1]:
                r = brentq(f, a, b, xtol=1e-15 * b, rtol=1e-14)
                m += (P(r) - P(a)) if inside[i] else (P(b) - P(r))
        tot += wt * m
    return tot


EPS = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5]
res = {}
for name, (K, Lam), scut in [("gaussian", k_gauss(), 40.0),
                             ("gaussian_aniso(1,0.3)", k_aniso_gauss([1.0, 0.3]), 40.0),
                             ("product_logistic", k_product_logistic(), 300.0),
                             ("product_laplace(kinks)", k_product_laplace(), 300.0)]:
    res[name] = [float(smooth_readout(K, Lam, e, scut)) for e in EPS]
cc = np.array([0.5, 0.2])
for name, sdf in [("uniform_ball [jump]", lambda z: np.sqrt(np.sum(z * z, -1)) - 1),
                  ("uniform_cube [jump]", lambda z: np.max(np.abs(z), -1) - 1),
                  ("off-centre ball c=(0.5,0.2) [jump]", lambda z: np.sqrt(np.sum((z - cc) ** 2, -1)) - 1)]:
    res[name] = [float(fd_elasticity(lambda ee: np.log(set_mass(sdf, ee)), e, h=2e-3)) for e in EPS]
out = {"eps": EPS, "R_dens": res}
print("eps", EPS)
for k, v in res.items():
    print(f"{k:40s}", " ".join(f"{x:.6f}" for x in v))
with open("ex1b_results.json", "w") as f:
    json.dump(out, f, indent=1)
