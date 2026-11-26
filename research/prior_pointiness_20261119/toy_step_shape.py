"""Exact oracle Full at the centre of a d-dim Gaussian blob X ~ N(0, I_d) embedded in R^D, for three radial noise
families with unit coordinate variance. Only distances s = ||x - X|| ~ chi_d enter:
    Full(lam) = lam d/dlam log E_s[k(s/lam)] = E_s[k(s/lam) g(s/lam)] / E_s[k(s/lam)],  g(r) = -r (log k)'(r).
Gaussian closed form: Full = d / (1 + lam^2).
Student is computed twice: from its profile, and from the scale-mixture identity
    Full_S(lam) = E_{W ~ pi}[d / (1 + lam^2 W)],  pi(w) ~ f_W(w) (1 + lam^2 w)^(-d/2) (lam^2 w)^(-(D-d)/2),
with W ~ InvGamma(nu/2, (nu-2)/2) (so E W = 1). Agreement checks the identity of board section 2A.
Reported per kernel: step width ln lam(Full = 0.1 d) - ln lam(Full = 0.9 d) (Gaussian: 2 ln 3 = 2.197) and the
shift of the midpoint ln lam(Full = d/2) relative to the Gaussian (Gaussian midpoint: lam = 1).
Run: /opt/conda/bin/python3 toy_step_shape.py
"""
import json
import numpy as np
from scipy import stats
from scipy.special import gammaln, logsumexp

LAM = np.exp(np.linspace(-9, 6, 3001))


def s_grid(d):
    s = np.exp(np.linspace(np.log(1e-8), np.log(stats.chi(d).isf(1e-14)), 6000))
    logw = stats.chi(d).logpdf(s) + np.log(s)            # integrate in log s
    return s, logw


def full_from_profile(d, logk, g):
    s, logw = s_grid(d)
    out = []
    for lam in LAM:
        r = s / lam
        a = logw + logk(r)
        out.append(np.exp(logsumexp(a, b=g(r)) - logsumexp(a)))
    return np.array(out)


def gen_gauss(D, beta):
    k = D / beta
    c = np.exp((beta / 2) * (np.log(D) + gammaln(k) - gammaln(k + 2 / beta)))
    return (lambda r: -r ** beta / c), (lambda r: beta * r ** beta / c), c


def student(D, nu):
    c, m = nu - 2.0, (D + nu) / 2.0
    return (lambda r: -m * np.log1p(r * r / c)), (lambda r: 2 * m * r * r / (c + r * r)), c


def student_mixture(D, d, nu):
    logw_grid = np.linspace(-25, 12, 8000)
    w = np.exp(logw_grid)
    logf = stats.invgamma(nu / 2, scale=(nu - 2) / 2).logpdf(w) + logw_grid
    out = []
    for lam in LAM:
        a = logf - 0.5 * d * np.log1p(lam * lam * w) - 0.5 * (D - d) * np.log(lam * lam * w)
        out.append(np.exp(logsumexp(a, b=d / (1 + lam * lam * w)) - logsumexp(a)))
    return np.array(out)


def crossings(f, d):
    x = np.log(LAM)
    def at(level):  # f decreases in lam
        i = np.where((f[:-1] >= level) & (f[1:] < level))[0][0]
        return x[i] + (level - f[i]) * (x[i + 1] - x[i]) / (f[i + 1] - f[i])
    return at(0.9 * d), at(0.5 * d), at(0.1 * d)


rows = []
for D, ds in ((3, (2,)), (30, (2, 20)), (784, (2, 20)), (3072, (2, 20))):
    for d in ds:
        gauss = d / (1 + LAM ** 2)
        kernels = {"gauss": gauss}
        lk, g, _ = gen_gauss(D, 2.0); kernels["gengauss_b2_check"] = full_from_profile(d, lk, g)
        for beta in (3, 4, 8):
            lk, g, _ = gen_gauss(D, beta); kernels[f"gengauss_b{beta}"] = full_from_profile(d, lk, g)
        for nu in (30, 10, 5, 3):
            lk, g, _ = student(D, nu); kernels[f"student_nu{nu}"] = full_from_profile(d, lk, g)
        kernels["student_nu5_mixture_check"] = student_mixture(D, d, 5)
        for name, f in kernels.items():
            a, mid, b = crossings(f, d)
            rows.append({"D": D, "d": d, "kernel": name, "width": b - a, "mid_shift": mid})
            print(f"D={D:5d} d={d:2d} {name:28s} width={b - a:6.3f}  midpoint shift={mid:+7.3f}")
json.dump(rows, open("toy_step_shape.json", "w"), indent=1)
