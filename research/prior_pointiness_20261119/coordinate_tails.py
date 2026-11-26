"""Tail of one coordinate, P(Z_1 > t), for unit-variance radial noises vs the Gaussian, as D grows.

Radial noise Z = R U, U ~ Unif(S^{D-1}) independent of R, scaled so that Var(Z_1) = 1 (E R^2 = D).
P(Z_1 > t) = E_R[ P(U_1 > t/R) ],  P(U_1 > s) = 0.5 * BetaSF(s^2; 1/2, (D-1)/2) for 0 <= s < 1.
Cases: uniform on the sphere (R = sqrt(D), the lightest radial law), radial generalized Gaussian
exp(-||z||^beta / c) with beta = 4 (R^beta / c ~ Gamma(D/beta)), and radial Student nu = 5 (coordinate is t_5).
Reported: log10 P(Z_1 > t) and the ratio to the Gaussian tail.
Run: /opt/conda/bin/python3 coordinate_tails.py
"""
import json
import numpy as np
from scipy import stats, integrate
from scipy.special import gammaln


def p_u1_greater(s, D):
    s = np.asarray(s, float)
    out = np.zeros_like(s)
    inside = s < 1
    out[inside] = 0.5 * stats.beta.sf(s[inside] ** 2, 0.5, (D - 1) / 2)
    return out


def sphere(t, D):
    return float(p_u1_greater(np.array([t / np.sqrt(D)]), D)[0])


def gen_gauss(t, D, beta):
    # R^beta / c ~ Gamma(k), k = D/beta; choose c so that E R^2 = D.
    k = D / beta
    log_m2 = gammaln(k + 2 / beta) - gammaln(k)          # E[(R^beta/c)^(2/beta)] in log
    scale = np.exp(0.5 * (np.log(D) - log_m2))            # R = scale * G^(1/beta), G ~ Gamma(k)
    g = stats.gamma(k)
    lo, hi = g.ppf(1e-300) if False else 0.0, g.isf(1e-30)
    f = lambda x: g.pdf(x) * p_u1_greater(np.array([t / (scale * x ** (1 / beta))]), D)[0]
    # split the integral where U_1 can exceed the threshold (scale * x^(1/beta) > t)
    x0 = (t / scale) ** beta
    val, _ = integrate.quad(f, x0, max(hi, x0 * 50), limit=400, epsabs=0, epsrel=1e-10, points=None)
    return float(val)


def student(t, nu):
    return float(stats.t.sf(t * np.sqrt(nu / (nu - 2)), nu))


rows = []
for D in (3, 30, 784, 3072):
    for t in (2, 3, 5, 7.5, 10):
        g = float(stats.norm.sf(t))
        row = {"D": D, "t": t, "log10_gauss": np.log10(g)}
        for name, val in (("sphere", sphere(t, D)), ("gen_gauss_beta4", gen_gauss(t, D, 4)),
                          ("student_nu5", student(t, 5))):
            row[f"log10_{name}"] = float(np.log10(val)) if val > 0 else float("-inf")
            row[f"ratio_{name}"] = val / g
        rows.append(row)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})
json.dump(rows, open("coordinate_tails.json", "w"), indent=1)
print("onset (4D)^(1/4):", {D: round((4 * D) ** 0.25, 2) for D in (3, 30, 784, 3072)})
