"""Radial non-increasing kernels are mixtures of uniform balls (layer-cake formula), CPU.

For K(z) = k(|z|) with k non-increasing, k(s) = integral over tau > s of (-dk)(tau), hence
    phi_K(eps) = integral m(eps tau) (-dk)(tau),         m(r) = mu(B(x, r)),
and, if m is absolutely continuous with elasticity E(r) = r m'(r)/m(r) (the uniform-ball readout),
    R_dens^K(eps) = integral E(eps tau) w_eps(d tau),   w_eps(d tau) proportional to m(eps tau)(-dk)(tau).
So the readout of such a kernel is a weighted average of uniform-ball readouts over radii eps*tau.

Check 1: for the paper's log-periodic example (m(r) = 0.8 r (1 + (cos log r + sin log r)/4)) the
         Gaussian readout computed directly equals the weighted average of ball readouts.
Check 2: for exactly d-dimensional mass m(r) = r^d and Gaussian k, the weight w(d tau) is
         proportional to tau^{d+1} exp(-tau^2/2): the chi law with d+2 degrees of freedom.
         We print its quantiles: which ball radii (in units of eps) the Gaussian readout probes.
"""
import json
import numpy as np
from scipy.stats import chi
from common import log_panel_nodes

out = {}
m = lambda r: 0.8 * r * (1 + 0.25 * (np.cos(np.log(r)) + np.sin(np.log(r))))
p = lambda r: 0.8 * (1 + 0.5 * np.cos(np.log(r)))
E = lambda r: r * p(r) / m(r)
rows = []
for eps in [1e-3, 3e-4, 1e-4, 3e-5]:
    tau, w = log_panel_nodes(1e-12, 40.0, 60, 20)
    # direct Gaussian readout: integral (r/eps)^2 exp(-(r/eps)^2/2) dm(r) / integral exp(...) dm(r)
    g = np.exp(-0.5 * tau ** 2) * p(eps * tau) * w
    direct = np.sum(tau ** 2 * g) / np.sum(g)
    # mixture of balls: weights m(eps tau) * tau exp(-tau^2/2) d tau
    wt = m(eps * tau) * tau * np.exp(-0.5 * tau ** 2) * w
    mix = np.sum(E(eps * tau) * wt) / np.sum(wt)
    rows.append({"eps": eps, "gaussian readout (direct)": float(direct),
                 "weighted average of ball readouts": float(mix),
                 "ball readout at radius eps": float(E(eps))})
out["check 1"] = rows
rows = []
for d in [1, 2, 10, 100, 1000]:
    q = chi.ppf([0.05, 0.5, 0.95], d + 2)
    rows.append({"d": d, "tau quantiles 5%/50%/95%": [float(v) for v in q],
                 "the same divided by sqrt(d)": [float(v / np.sqrt(d)) for v in q],
                 "log-width log(q95/q05)": float(np.log(q[2] / q[0]))})
out["check 2: radii probed by the Gaussian readout"] = rows
print(json.dumps(out, indent=1))
with open("ex9_results.json", "w") as f:
    json.dump(out, f, indent=1)
