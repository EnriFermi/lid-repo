"""Uniform-ball readout on a differentiable but not C^1 curve with constant arc-length density.

Curve u(t) = (t, t^2 sin(1/t)), query x = u(0) = 0, data law = arc length (normalised on a
bounded piece; the normalisation cancels in every readout).
The curve is differentiable everywhere, but its unit tangent has no limit at 0, and the
arc-length element |u'(t)| = sqrt(1 + (2 t sin(1/t) - cos(1/t))^2) oscillates between 1 and
about sqrt(2). The magnified measures still converge, to 1.2160 * (length on a line)
(1.2160 = mean of sqrt(1 + cos^2) over a period), so (A1) holds with a flat tangent,
but the ball mass has an oscillating derivative.
Prediction: uniform-ball readout r m'(r)/m(r) oscillates in about [0.822, 1.163];
Gaussian readout tends to 1.

All integrals over t in (0, t1) are done in the variable v = 1/t on [1/t1, 1/t1 + 2 pi N]
(composite Gauss-Legendre, 8 panels per period), plus the mean-value tail MEAN / V.
"""
import json
import numpy as np
from scipy.optimize import brentq
from common import gl

MEAN = 1.2160067
N_PER = 600
xg, wg = gl(8)


def v_nodes(vmin, n_per=N_PER):
    V = vmin + 2 * np.pi * n_per
    edges = np.linspace(vmin, V, 8 * n_per + 1)
    lo, hi = edges[:-1], edges[1:]
    half, mid = 0.5 * (hi - lo), 0.5 * (hi + lo)
    return (mid[:, None] + half[:, None] * xg[None, :]).ravel(), (half[:, None] * wg[None, :]).ravel(), V


speed_v = lambda v: np.sqrt(1.0 + (2 * np.sin(v) / v - np.cos(v)) ** 2)
norm = lambda t: np.sqrt(t * t + t ** 4 * np.sin(1 / t) ** 2)


def arclen(t):
    v, w, V = v_nodes(1.0 / t)
    return np.sum(speed_v(v) / v ** 2 * w) + MEAN / V


def ball_readout(r):
    t = brentq(lambda s: norm(s) - r, r * 0.5, r * 1.5, xtol=1e-16)
    h = 1e-6
    dnorm = (norm(t * (1 + h)) - norm(t * (1 - h))) / (2 * h * t)
    # m(r) = 2 arclen(t(r));  r m'(r)/m(r) = r * speed(t) * t'(r) / arclen(t)
    return r * speed_v(1.0 / t) / dnorm / arclen(t)


def gauss_readout(eps):
    # integrate t from 12*eps down to about eps/200 (v up to about 200/eps), where the Gaussian
    # weight is 1 up to 1e-5; the remaining tail t < 1/V is added through its mean value
    v, w, V = v_nodes(1.0 / (12 * eps), n_per=int(np.ceil(200.0 / (2 * np.pi * eps))))
    t = 1 / v
    r2 = (t * t + t ** 4 * np.sin(v) ** 2) / eps ** 2
    g = np.exp(-0.5 * r2) * speed_v(v) / v ** 2 * w
    return np.sum(r2 * g) / (np.sum(g) + MEAN / V)


rs = np.exp(np.linspace(np.log(2e-3), np.log(1e-2), 2000))
RU = np.array([ball_readout(r) for r in rs])
out = {"uniform_ball_readout_min_max_for_r_in_[2e-3,1e-2]": [float(RU.min()), float(RU.max())],
       "predicted_range": [float(1 / MEAN), float(np.sqrt(2) / MEAN)],
       "gaussian_readout": {str(e): float(gauss_readout(e)) for e in [1e-2, 3e-3, 1e-3, 3e-4]}}
print(json.dumps(out, indent=1))
json.dump(out, open("ex4b_results.json", "w"), indent=1)
