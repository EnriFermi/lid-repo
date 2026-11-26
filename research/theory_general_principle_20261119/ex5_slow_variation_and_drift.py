"""Two ways in which (A1) of the paper fails although the density readout still converges.

(i) Slowly varying ball mass. X = (T, 0), T in (0, 1/e) with density proportional to
    1 / log(1/t). Then m(r) = mu(B(0,r)) ~ r / log(1/r): m(r)/r -> 0, so no nonzero finite
    limit exists under the eps^{-d} normalisation of (A1) with d = 1. But m is regularly
    varying with index 1, and normalising by m(eps) gives a limit. Prediction: every readout
    tends to 1, at the slow rate 1/log(1/eps).

(ii) Slow drift of the shape. X = T (cos th(T), sin th(T)), T ~ Uniform(0,1),
    th(t) = 2 sqrt(log(1/t)). The direction of the curve keeps turning for ever, so the
    magnified measures have no limit; every subsequential limit is a straight ray (which is
    1-homogeneous). Prediction: every readout with a smooth kernel tends to 1, although
    eps^{D-d} rho_eps(x) has no limit for a non-radial kernel.
"""
import json
import numpy as np
from common import curve_readout, k_gauss, k_aniso_gauss, k_product_logistic, log_panel_nodes

out = {}
EPS = [1e-2, 1e-4, 1e-8, 1e-16, 1e-32, 1e-64]

# ---------------------------------------------------------------- (i)
T_HI = np.exp(-1.0)
p = lambda t: 1.0 / np.log(1.0 / np.abs(t))
u = lambda t: np.stack([t, np.zeros_like(t)], axis=-1)


def mass(r):
    t, w = log_panel_nodes(r * 1e-30, r, 30, 20)
    return np.sum(p(t) * w)


K, Lam = k_gauss()
rowG, rowU, rowM, pred = [], [], [], []
for e in EPS:
    rowG.append(float(curve_readout(K, Lam, u, p, e, t_lo=1e-30, t_hi=T_HI, s_cut=40.0,
                                    per_decade=30)[2]))
    rowU.append(float(e * p(e) / mass(e)))
    rowM.append(float(mass(e) / e))
    pred.append(float(1.0 + 1.0 / np.log(1.0 / e)))
out["(i) density 1/log(1/t) on a line"] = {
    "eps": EPS,
    "gaussian_readout": rowG,
    "uniform_ball_readout": rowU,
    "1 + 1/log(1/eps) (first-order prediction)": pred,
    "m(eps)/eps (tends to 0: no limit under eps^-d normalisation)": rowM,
}

# ---------------------------------------------------------------- (ii)
th = lambda t: 2.0 * np.sqrt(np.log(1.0 / t))
uS = lambda t: np.stack([t * np.cos(th(t)), t * np.sin(th(t))], axis=-1)
pS = lambda t: np.ones_like(t)
EPS2 = [1e-2, 1e-4, 1e-8, 1e-16, 1e-32, 1e-64, 1e-128]
res = {}
for name, (KK, LL), scut in [("gaussian_isotropic", k_gauss(), 40.0),
                             ("gaussian_aniso(1,0.3)", k_aniso_gauss([1.0, 0.3]), 40.0),
                             ("product_logistic", k_product_logistic(), 300.0)]:
    vals, level = [], []
    for e in EPS2:
        ph, ps, R = curve_readout(KK, LL, uS, pS, e, t_lo=1e-30, t_hi=min(1.0, 1e3 * e),
                                  s_cut=scut, per_decade=120)
        vals.append(float(R))
        level.append(float(ph / e))  # eps^{D-d} rho_eps(x) up to a constant
    res[name] = {"R_dens": vals, "phi/eps (prefactor; must converge under (A1))": level}
# envelope of the deviation for the anisotropic Gaussian over windows of eps, compared with the
# first-order prediction R - 1 ~ (d log L / d th)(th(eps)) * d th / d log eps, where
# L(th) = integral_0^inf K(-s (cos th, sin th)) ds = sqrt(pi/2) / sqrt(cos^2 th + sin^2 th / sigma2^2)
KK, LL = k_aniso_gauss([1.0, 0.3])
a = 1.0 / 0.3 ** 2 - 1.0
dlogL = lambda thv: -0.5 * a * np.sin(2 * thv) / (1.0 + a * np.sin(thv) ** 2)
wins = [(1e-2, 1e-4), (1e-4, 1e-8), (1e-8, 1e-16), (1e-16, 1e-32), (1e-32, 1e-64), (1e-64, 1e-128)]
env, env_pred, env_resid = [], [], []
for hi_e, lo_e in wins:
    es = np.exp(np.linspace(np.log(lo_e), np.log(hi_e), 241))
    R = np.array([curve_readout(KK, LL, uS, pS, e, t_lo=1e-30, t_hi=min(1.0, 1e3 * e),
                                s_cut=40.0, per_decade=120)[2] for e in es])
    pr = dlogL(th(es)) * (-1.0 / np.sqrt(np.log(1.0 / es)))
    env.append(float(np.max(np.abs(R - 1.0))))
    env_pred.append(float(np.max(np.abs(pr))))
    env_resid.append(float(np.max(np.abs(R - 1.0 - pr))))
res["aniso_gaussian: windows of eps"] = [list(w) for w in wins]
res["aniso_gaussian: max |R_dens - 1| in window"] = env
res["aniso_gaussian: max |first-order drift prediction| in window"] = env_pred
res["aniso_gaussian: max |R_dens - 1 - prediction| in window"] = env_resid
res["direction angle th(eps) mod 2pi (rad)"] = [float(th(e) % (2 * np.pi)) for e in EPS2]
res["turning rate d th/d log eps = -1/sqrt(log(1/eps))"] = [float(-1 / np.sqrt(np.log(1 / e))) for e in EPS2]
out["(ii) slowly turning curve"] = {"eps": EPS2, **res}

print(json.dumps(out, indent=1))
with open("ex5_results.json", "w") as f:
    json.dump(out, f, indent=1)
