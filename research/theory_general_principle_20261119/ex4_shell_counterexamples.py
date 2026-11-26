"""Jump kernels need more from the data than weak convergence of magnified measures.

Data (d = 1): X = (T, 0) in R^2 (a straight half-line), T in (0,1) with density
    p(t) = c (1 + 0.5 cos((log t)^2)),   query x = 0.
The oscillation of p becomes faster and faster on the log scale, so it averages out under
magnification: eps^{-1} * (law of X/eps) converges weakly to c * (length on the half-line).
Hence (A1) of the paper holds with a flat one-sided tangent, d = 1, and mu(B(0,r))/r -> c.
But the density p has no limit at the query, so the mass of a thin spherical shell is not
proportional to its thickness in a stable way.

We print |R_dens(eps) - 1| for kernels ordered by smoothness along rays:
  Gaussian, radial Laplace (smooth in r > 0),
  trapezoid kernels k(r) = clip((1 + w - r)/w, 0, 1) (Lipschitz, slope 1/w at the edge),
  triangular (w = 1, kink), and the uniform ball (jump; w -> 0).
For each eps we scan one window of log eps of length 1.0 and report the largest deviation.

Second data set: p(t) = 1 + 0.5 cos(1/t) (bounded density on a line, discontinuous at 0).
There the uniform-ball readout is r p(r)/m(r) with m(r) = r + 0.5 * integral_0^r cos(1/t) dt
(closed form through the sine integral).
"""
import json
import numpy as np
from scipy.special import sici
from common import log_panel_nodes

out = {}
p = lambda t: 1.0 + 0.5 * np.cos(np.log(t) ** 2)


def nodes(lo, hi, eps):
    # panels dense enough for the chirp: local log-frequency is 2|log t|
    per_dec = int(60 + 12 * abs(np.log(lo)))
    return log_panel_nodes(lo, hi, per_dec, 20)


def mass(r):
    t, w = nodes(r * 1e-12, r, r)
    return np.sum(p(t) * w) + r * 1e-12  # tail below lo: p ~ 1 on average, negligible


def readout_profile(k, lam, eps, supp):
    """k, lam: radial profile and -r k'(r); supp: support radius (None = unbounded)."""
    hi = min(1.0, (supp if supp is not None else 60.0) * eps)
    t, w = nodes(eps * 1e-12, hi, eps)
    s = t / eps
    return np.sum(lam(s) * p(t) * w) / np.sum(k(s) * p(t) * w)


def trapezoid(wd):
    # k = 1 on [0,1], linear down to 0 on [1, 1+wd]; -r k'(r) = r/wd on (1, 1+wd)
    k = lambda s: np.clip((1.0 + wd - s) / wd, 0.0, 1.0)
    lam = lambda s: np.where((s > 1.0) & (s < 1.0 + wd), s / wd, 0.0)
    return k, lam


def trapezoid_readout(wd, eps):
    # integrate the two smooth pieces separately so that panel edges sit on the kinks
    t1, w1 = nodes(eps * 1e-12, eps, eps)
    t2, w2 = nodes(eps, eps * (1 + wd), eps)
    k, lam = trapezoid(wd)
    num = np.sum(lam(t2 / eps) * p(t2) * w2)
    den = np.sum(p(t1) * w1) + np.sum(k(t2 / eps) * p(t2) * w2)
    return num / den


profiles = {
    "gaussian": (lambda s: np.exp(-0.5 * s * s), lambda s: s * s * np.exp(-0.5 * s * s), None),
    "radial_laplace": (lambda s: np.exp(-s), lambda s: s * np.exp(-s), None),
    "triangular(kink)": (lambda s: np.clip(1 - s, 0, None), lambda s: np.where(s < 1, s, 0.0), 1.0),
    "epanechnikov(kink)": (lambda s: np.clip(1 - s * s, 0, None),
                           lambda s: np.where(s < 1, 2 * s * s, 0.0), 1.0),
}
centres = [1e-2, 1e-4, 1e-6, 1e-8, 1e-12, 1e-16]
table = {}
for name, (k, lam, supp) in profiles.items():
    row = []
    for c in centres:
        es = np.exp(np.log(c) + np.linspace(-0.5, 0.5, 41))
        row.append(float(max(abs(readout_profile(k, lam, e, supp) - 1.0) for e in es)))
    table[name] = row
for wd in [0.3, 0.1, 0.03]:
    row = []
    for c in centres:
        es = np.exp(np.log(c) + np.linspace(-0.5, 0.5, 41))
        row.append(float(max(abs(trapezoid_readout(wd, e) - 1.0) for e in es)))
    table[f"trapezoid edge width {wd} (Lipschitz)"] = row
row = []
rowm = []
for c in centres:
    es = np.exp(np.log(c) + np.linspace(-0.5, 0.5, 41))
    row.append(float(max(abs(e * p(e) / mass(e) - 1.0) for e in es)))
    rowm.append(float(max(abs(mass(e) / e - 1.0) for e in es)))
table["uniform_ball(jump)"] = row
table["[ball mass] |m(eps)/eps - 1|"] = rowm
# secant readout for the ball with factor a = e (no derivative): needs only regular variation
row = []
for c in centres:
    es = np.exp(np.log(c) + np.linspace(-0.5, 0.5, 21))
    row.append(float(max(abs(np.log(mass(e * np.e) / mass(e)) - 1.0) for e in es)))
table["uniform_ball secant slope between eps and e*eps"] = row
out["chirp_density_on_a_line"] = {"window_centres_eps": centres,
                                  "max_abs_deviation_of_readout_from_1": table}

# ---- second data set: p(t) = 1 + 0.5 cos(1/t)
def m2(r):
    si, ci = sici(1.0 / r)
    return r + 0.5 * (r * np.cos(1.0 / r) - (np.pi / 2 - si))


rs = np.exp(np.linspace(np.log(1e-4), np.log(1e-2), 200001))
R2 = rs * (1 + 0.5 * np.cos(1 / rs)) / m2(rs)
out["cos(1/t)_density_on_a_line"] = {
    "uniform_ball_readout_min_max_for_r_in_[1e-4,1e-2]": [float(R2.min()), float(R2.max())],
    "ball_mass_ratio_m(r)/r_min_max": [float((m2(rs) / rs).min()), float((m2(rs) / rs).max())],
}

print(json.dumps(out, indent=1))
with open("ex4_results.json", "w") as f:
    json.dump(out, f, indent=1)
