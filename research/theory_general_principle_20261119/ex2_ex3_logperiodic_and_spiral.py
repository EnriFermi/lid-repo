"""Checks for the two oscillating examples (CPU, exact quadrature, no sampling).

Example A (paper, app:tangent-proof): X = (T, 0), T on (0,1) with density
    p(t) = (4/5) (1 + 0.5 cos(log t)),   query x = 0, D = 2, d = 1.
  Ball mass m(r) = (4/5) r [1 + (cos log r + sin log r)/4]: numerical LID = 1,
  but m is NOT regularly varying (m(a r)/m(r) has no limit).

Example B (journal 2026-11-01): X = T (cos th(T), sin th(T)), T ~ Uniform(0,1),
    th(t) = 1.2 sin(log t),  query x = 0, D = 2, d = 1.
  Ball mass m(r) = r exactly (regularly varying, even "smoothly"), but the
  magnified measures have no limit and are not asymptotically zoom invariant.

For every kernel we print min / max of the density readout
    R_dens(eps) = eps phi'(eps)/phi(eps),  phi(eps) = integral K((x-u)/eps) mu(du),
over a grid of eps covering several log-periods (period of log eps is 2 pi).
For Gaussian noise we also print Response = tr Cov_{Z ~ posterior}(Z) and the
correction = |E_{Z ~ posterior} Z|^2, where Z = (x - X)/eps and the posterior is the
law of X given Y_eps = x.
"""
import json
import numpy as np
from common import (curve_readout, k_gauss, k_aniso_gauss, k_radial_laplace, k_product_laplace,
                    k_product_logistic, k_radial_student, k_triangular, k_epanechnikov,
                    log_panel_nodes)

out = {}

# eps grid: three log-periods below eps = 1e-3 (so that the truncation at T < 1 is invisible)
logeps = np.linspace(np.log(1e-3) - 6 * np.pi, np.log(1e-3), 361)
EPS = np.exp(logeps)

# ---------------------------------------------------------------- Example A
uA = lambda t: np.stack([t, np.zeros_like(t)], axis=-1)
pA = lambda t: 0.8 * (1.0 + 0.5 * np.cos(np.log(t)))
mA = lambda r: 0.8 * r * (1.0 + 0.25 * (np.cos(np.log(r)) + np.sin(np.log(r))))

resA = {}
kernelsA = {
    "gaussian": (k_gauss(), 40.0),
    "radial_laplace": (k_radial_laplace(), 200.0),
    "product_logistic": (k_product_logistic(), 200.0),
    "radial_student_nu3": (k_radial_student(3.0, 2), None),
    "triangular(kink)": (k_triangular(), 1.0),
    "epanechnikov(kink)": (k_epanechnikov(), 1.0),
}
for name, ((K, Lam), scut) in kernelsA.items():
    R = np.array([curve_readout(K, Lam, uA, pA, e, s_cut=scut)[2] for e in EPS])
    resA[name] = [float(R.min()), float(R.max())]
# uniform ball: R = r m'(r)/m(r) = r p(r)/m(r), exact
RU = EPS * pA(EPS) / mA(EPS)
resA["uniform_ball(jump)"] = [float(RU.min()), float(RU.max())]
# secant (finite-difference) readout with a factor a = e between the two scales
sec = np.log(mA(EPS * np.e) / mA(EPS))
resA["uniform_ball_secant_factor_e"] = [float(sec.min()), float(sec.max())]
# paper's closed form for the Gaussian limits: 1 +- |M|/(2A) at extreme phases is not exact, but
# the two phases quoted in the paper give 1 and 1 - 1/(2 sqrt(cosh(pi/2)))
resA["paper_value_1_minus_1_over_2sqrtcosh"] = float(1 - 1 / (2 * np.sqrt(np.cosh(np.pi / 2))))
# regular-variation test of the ball mass: m(2r)/m(r) over the grid
ratio = mA(2 * EPS) / mA(EPS)
resA["ballmass_ratio_m(2r)/m(r)_min_max"] = [float(ratio.min()), float(ratio.max())]
out["A_logperiodic_density_on_a_line"] = resA

# ---------------------------------------------------------------- Example B
th = lambda t: 1.2 * np.sin(np.log(t))
uB = lambda t: np.stack([t * np.cos(th(t)), t * np.sin(th(t))], axis=-1)
pB = lambda t: np.ones_like(t)

resB = {}
kernelsB = {
    "gaussian_isotropic": (k_gauss(), 40.0),
    "radial_laplace": (k_radial_laplace(), 200.0),
    "radial_student_nu3": (k_radial_student(3.0, 2), None),
    "triangular(kink,radial)": (k_triangular(), 1.0),
    "gaussian_aniso_sigma2=0.3": (k_aniso_gauss([1.0, 0.3]), 40.0),
    "product_logistic": (k_product_logistic(), 200.0),
    "product_laplace": (k_product_laplace(), 200.0),
}
for name, ((K, Lam), scut) in kernelsB.items():
    R = np.array([curve_readout(K, Lam, uB, pB, e, s_cut=scut)[2] for e in EPS])
    resB[name] = [float(R.min()), float(R.max())]
resB["uniform_ball(jump)"] = [1.0, 1.0]  # m(r) = r exactly, so r m'(r)/m(r) = 1 for r < 1


# uniform cube [-1,1]^2 (jump, not radial): mass of {t : |u(t)|_inf < eps}
def cube_mass(eps, n=400001):
    # the sup-norm gauge tau(t) = t * max(|cos th|, |sin th|); find the set {tau < eps} on a fine log grid
    t = np.exp(np.linspace(np.log(eps) - 3.0, np.log(eps) + 1.0, n))
    tau = t * np.maximum(np.abs(np.cos(th(t))), np.abs(np.sin(th(t))))
    inside = tau < eps
    # all t below the grid are inside (tau <= t < eps there)
    mass = t[0]
    # trapezoid in t of the indicator with linear interpolation of crossings
    dt = np.diff(t)
    both = inside[1:] & inside[:-1]
    mass += np.sum(dt[both])
    cross = inside[1:] ^ inside[:-1]
    idx = np.nonzero(cross)[0]
    for i in idx:
        f0, f1 = tau[i] - eps, tau[i + 1] - eps
        frac = f0 / (f0 - f1)
        mass += dt[i] * (frac if inside[i] else (1 - frac))
    return mass


h = 1e-3
Rc = np.array([(np.log(cube_mass(e * np.exp(h))) - np.log(cube_mass(e * np.exp(-h)))) / (2 * h)
               for e in EPS[::6]])
resB["uniform_cube(jump,non-radial)_centred_difference_h=1e-3"] = [float(Rc.min()), float(Rc.max())]

# Response and correction for isotropic Gaussian noise
resp, corr, dens = [], [], []
for e in EPS:
    t, w = log_panel_nodes(1e-14 * e, min(1.0, 40 * e), 60, 20)
    z = -uB(t) / e
    wt = np.exp(-0.5 * np.sum(z * z, axis=-1)) * w
    Z0 = wt.sum()
    mean = (z * wt[:, None]).sum(0) / Z0
    second = (np.sum(z * z, axis=-1) * wt).sum() / Z0
    corr.append(float(mean @ mean))
    resp.append(float(second - mean @ mean))
    dens.append(float(second))
resB["gaussian_isotropic_Response_trCov"] = [min(resp), max(resp)]
resB["gaussian_isotropic_correction"] = [min(corr), max(corr)]
resB["gaussian_isotropic_Response_plus_correction"] = [min(dens), max(dens)]
out["B_bounded_spiral"] = resB

print(json.dumps(out, indent=1))
with open("ex2_ex3_results.json", "w") as f:
    json.dump(out, f, indent=1)
