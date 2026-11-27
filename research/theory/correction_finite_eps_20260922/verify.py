"""Numerical checks for correction_finite_eps.tex.

W = (X - x)/eps under the Gaussian posterior at x; Full = E|W|^2,
Response = tr Cov W, C = |E W|^2.
"""

import numpy as np
from scipy.special import ive
from scipy.stats import chi2


def moments(P, w):
    w = w / w.sum()
    m = (w[..., None] * P).reshape(-1, P.shape[-1]).sum(0)
    full = (w * (P ** 2).sum(-1)).sum()
    return full - m @ m, m @ m, full


def graph_surface(a, b, eps, n=801, L=7):
    """Uniform area density on z = (a u^2 + b v^2)/2, query at the origin."""
    z = np.linspace(-L, L, n)
    U, V = np.meshgrid(z * eps, z * eps)
    P = np.stack([U, V, 0.5 * (a * U ** 2 + b * V ** 2)], -1) / eps
    J = np.sqrt(1 + (a * U) ** 2 + (b * V) ** 2)
    return moments(P, np.exp(-0.5 * (P ** 2).sum(-1)) * J)


def main():
    print("graph surfaces: measured / predicted coefficients of eps^2")
    for a, b in [(1, -0.5), (1, 0.3), (1, 1)]:
        H2, II2 = (a + b) ** 2, a * a + b * b
        scal = H2 - II2
        for eps in (0.1, 0.05):
            R, C, F = graph_surface(a, b, eps)
            print(f"  a={a:+} b={b:+} eps={eps}: resp {(R - 2) / eps**2:+.4f}/{-scal / 2:+.4f}"
                  f"  C {C / eps**2:.4f}/{H2 / 4:.4f}  full {(F - 2) / eps**2:+.4f}/{(2 * II2 - H2) / 4:+.4f}")

    print("circle rho=1: von Mises closed form vs quadrature")
    th = np.linspace(-np.pi, np.pi, 400001)
    for eps in (0.1, 0.3):
        a = 1 / eps ** 2
        A = ive(1, a) / ive(0, a)
        P = np.stack([np.sin(th), np.cos(th) - 1], 1) / eps
        R, C, F = moments(P, np.exp(-0.5 * (P ** 2).sum(1)))
        print(f"  eps={eps}: full {2 * a * (1 - A):.8f}/{F:.8f}  C {a * (1 - A) ** 2:.8f}/{C:.8f}"
              f"  resp {a * (1 - A * A):.8f}/{R:.8f}  (1+eps^4/8={1 + eps**4 / 8:.8f})")

    print("sphere S^2 rho=1: Archimedes closed form vs quadrature in t=cos(theta)")
    for eps in (0.3, 0.6):
        a = 1 / eps ** 2
        t = np.linspace(-1, 1, 2_000_001)
        w = np.exp(a * (t - 1))
        w[[0, -1]] *= 0.5
        w /= w.sum()
        full = (w * 2 * a * (1 - t)).sum()
        print(f"  eps={eps}: full {2 - 4 * a / np.expm1(2 * a):.10f}/{full:.10f}")

    print("flat line, Gaussian density tau=1")
    s = np.linspace(-30, 30, 600001)
    for eps, x in [(0.3, 0.0), (0.3, 1.5)]:
        w = np.exp(-s ** 2 / 2 - ((s - x) / eps) ** 2 / 2)
        R, C, F = moments(((s - x) / eps)[:, None], w)
        S = 1 + eps ** 2
        print(f"  eps={eps} x={x}: resp {R:.10f}/{1 / S:.10f}  C {C:.10f}/{eps**2 * x * x / S**2:.10f}")

    print("P(chi2_d < 2d):", {d: round(chi2.cdf(2 * d, d), 3) for d in (1, 2, 5, 10, 100)})


if __name__ == "__main__":
    main()
