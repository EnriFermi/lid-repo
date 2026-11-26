"""Response and correction for uniform-ball noise (kernel with a jump), exact geometry, CPU.

For K = indicator of the unit ball the posterior law of X given Y_eps = y is the data law
restricted to the ball B(y, eps), so
    rho_eps(y) = c eps^{-D} mu(B(y, eps)),      b_eps(y) = E_{X ~ mu(. | X in B(y,eps))}[X]
(the centroid of the data inside the ball). We compute, at the query x,
    Response   = tr J b_eps(x)                      (finite differences in y),
    correction = (b_eps(x) - x) . grad log rho_eps(x) (finite differences in y),
    R_dens     = D + eps d/d eps log rho_eps(x) = eps d/d eps log mu(B(x, eps)).
The identity R_dens = Response + correction is a check of the code; the limits are the result.

Case 1 (interior point, d = 1, D = 2): data on the unit circle with density proportional to
        1 + 0.5 sin(angle) with respect to arc length; query x = (1, 0).
        Prediction: Response -> 1, correction -> 0.
Case 2 (end point, d = 1, D = 2): data on the arc angle in (0, 2) of the unit circle, uniform;
        query x = (1, 0) is an end point. Prediction from the half-line tangent:
        Response -> 1/2, correction -> 1/2 (Gaussian noise gives 1 - 2/pi and 2/pi instead).
Case 3 (half-plane, d = 2): closed form, Response = 2 - 16/(3 pi^2), correction = 16/(3 pi^2).
"""
import json
import numpy as np
from scipy.optimize import brentq
from common import gl

out = {}
xg, wg = gl(40)


def arc_stats(y, eps, a_lo, a_hi, dens):
    """mass and first moment of the circle data inside B(y, eps); angles restricted to (a_lo, a_hi)."""
    f = lambda a: (np.cos(a) - y[0]) ** 2 + (np.sin(a) - y[1]) ** 2 - eps * eps
    # the set {a : f(a) < 0} is an interval around the angle of y (for small eps)
    a0 = np.arctan2(y[1], y[0])
    hi = brentq(f, a0, a0 + 0.5, xtol=1e-16) if f(a0 + 0.5) > 0 else a0 + 0.5
    lo = brentq(f, a0 - 0.5, a0, xtol=1e-16) if f(a0 - 0.5) > 0 else a0 - 0.5
    lo, hi = max(lo, a_lo), min(hi, a_hi)
    mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
    a = mid + half * xg
    w = wg * half * dens(a)
    m = np.sum(w)
    mom = np.array([np.sum(w * np.cos(a)), np.sum(w * np.sin(a))])
    return m, mom / m


def readouts(eps, a_lo, a_hi, dens):
    x = np.array([1.0, 0.0])
    h = 1e-4 * eps
    J = np.zeros((2, 2))
    g = np.zeros(2)
    for j in range(2):
        e = np.zeros(2)
        e[j] = h
        mp, bp = arc_stats(x + e, eps, a_lo, a_hi, dens)
        mm, bm = arc_stats(x - e, eps, a_lo, a_hi, dens)
        J[:, j] = (bp - bm) / (2 * h)
        g[j] = (np.log(mp) - np.log(mm)) / (2 * h)
    m0, b0 = arc_stats(x, eps, a_lo, a_hi, dens)
    hh = 1e-4
    m1, _ = arc_stats(x, eps * np.exp(hh), a_lo, a_hi, dens)
    m2, _ = arc_stats(x, eps * np.exp(-hh), a_lo, a_hi, dens)
    rdens = (np.log(m1) - np.log(m2)) / (2 * hh)
    return {"eps": eps, "Response": float(np.trace(J)), "correction": float((b0 - x) @ g),
            "R_dens": float(rdens), "Response+correction-R_dens": float(np.trace(J) + (b0 - x) @ g - rdens)}


EPS = [0.3, 0.1, 0.03, 0.01, 0.003, 0.001]
out["case 1: interior point of a circle"] = [readouts(e, -np.pi, np.pi, lambda a: 1 + 0.5 * np.sin(a)) for e in EPS]
out["case 2: end point of an arc"] = [readouts(e, 0.0, 2.0, lambda a: np.ones_like(a)) for e in EPS]
out["case 3: half-plane, closed form"] = {"Response": float(2 - 16 / (3 * np.pi ** 2)),
                                           "correction": float(16 / (3 * np.pi ** 2)),
                                           "Gaussian values for comparison": [float(2 - 2 / np.pi), float(2 / np.pi)]}
print(json.dumps(out, indent=1))
with open("ex7_results.json", "w") as f:
    json.dump(out, f, indent=1)
