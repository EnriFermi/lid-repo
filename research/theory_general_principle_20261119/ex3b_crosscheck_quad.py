"""Independent cross-check of two spiral numbers (no code shared with common.py), CPU.

Why: the journal entry of 2026-11-01 reports, for the spiral X = T (cos th(T), sin th(T)),
th(t) = 1.2 sin(log t), T ~ Uniform(0,1), query x = 0, a density-readout range 0.58-1.34 for an
anisotropic Gaussian (sigma_2 = 0.3) and 0.987-1.008 for a product-logistic kernel.
ex2_ex3_logperiodic_and_spiral.py finds wider ranges (0.573-1.855 and 0.968-1.033) from the ratio
integral(-z.grad K) / integral(K). Here the same readout is computed differently: as a centred
difference of log Phi_K(eps) in log eps, with Phi_K(eps) = E_{T ~ Uniform(0,1)}[K(-X(T)/eps)]
evaluated by adaptive quadrature (scipy.integrate.quad) in the variable log t.
"""
import json
import numpy as np
from scipy.integrate import quad

th = lambda t: 1.2 * np.sin(np.log(t))


def phi(eps, K):
    f = lambda w: K(-np.exp(w) * np.cos(th(np.exp(w))) / eps,
                    -np.exp(w) * np.sin(th(np.exp(w))) / eps) * np.exp(w)
    edges = np.arange(np.log(eps) - 30, np.log(eps) + 6.0001, 0.5)
    return sum(quad(f, a, b, epsabs=0, epsrel=1e-12, limit=200)[0] for a, b in zip(edges[:-1], edges[1:]))


K_logistic = lambda a, b: 0.25 / np.cosh(0.5 * a) ** 2 * 0.25 / np.cosh(0.5 * b) ** 2
K_aniso = lambda a, b: np.exp(-0.5 * (a * a + (b / 0.3) ** 2))


def readout(eps, K, h=1e-4):
    return (np.log(phi(eps * np.exp(h), K)) - np.log(phi(eps * np.exp(-h), K))) / (2 * h)


rows = []
for le in [-11.620, -11.097, -10.311, -10.049]:
    e = float(np.exp(le))
    rows.append({"log_eps": le, "product_logistic": float(readout(e, K_logistic)),
                 "gaussian_aniso_sigma2_0.3": float(readout(e, K_aniso))})
    print(rows[-1])
json.dump(rows, open("ex3b_results.json", "w"), indent=1)
