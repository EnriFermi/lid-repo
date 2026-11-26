"""Step width of the exact Full at the centre of X ~ N(0, I_d) in R^D for the generalized t profile
k(r) = (1 + r^beta / nu)^(-(nu + D) / beta)  (nu = inf: exp(-r^beta / beta)), on a beta x nu grid.
Width = ln lam(Full = 0.1 d) - ln lam(Full = 0.9 d); the profile scale does not affect it (board 4g.3),
so no variance normalisation is needed here. Gaussian (beta = 2, nu = inf): 2 ln 3 = 2.197.
Run: /opt/conda/bin/python3 grid_step_width.py
"""
import json
import numpy as np
from scipy import stats
from scipy.special import logsumexp

LAM = np.exp(np.linspace(-12, 8, 4001))


def width(d, D, beta, nu):
    s = np.exp(np.linspace(np.log(1e-8), np.log(stats.chi(d).isf(1e-14)), 6000))
    logw = stats.chi(d).logpdf(s) + np.log(s)
    if np.isinf(nu):
        logk = lambda r: -r ** beta / beta
        g = lambda r: r ** beta
    else:
        logk = lambda r: -(nu + D) / beta * np.log1p(r ** beta / nu)
        g = lambda r: (nu + D) * r ** beta / (nu + r ** beta)
    f = []
    for lam in LAM:
        r = s / lam
        a = logw + logk(r)
        f.append(np.exp(logsumexp(a, b=g(r)) - logsumexp(a)))
    f, x = np.array(f), np.log(LAM)
    def at(level):
        i = np.where((f[:-1] >= level) & (f[1:] < level))[0][0]
        return x[i] + (level - f[i]) * (x[i + 1] - x[i]) / (f[i + 1] - f[i])
    return at(0.1 * d) - at(0.9 * d)


rows = []
for D, d in ((3, 2), (30, 2), (784, 2), (784, 20)):
    print(f"D={D} d={d}")
    for beta in (2, 3, 4, 8):
        line = []
        for nu in (3, 5, 10, 30, np.inf):
            w = width(d, D, beta, nu)
            rows.append({"D": D, "d": d, "beta": beta, "nu": None if np.isinf(nu) else nu, "width": w})
            line.append(f"{w:.3f}")
        print(f"  beta={beta}: " + "  ".join(line))
json.dump(rows, open("grid_step_width.json", "w"), indent=1)
