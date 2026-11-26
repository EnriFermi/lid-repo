"""Independent semi-analytic Gaussian-kernel reference for crescent (validation gate of mc.py).

X = 3u with (u1, u2) uniform on the 2-D crescent C = {x1^2 + x2^2 <= 9, x1^2 + (x2 - 0.3)^2 >= 2.697^2} and X3 ~ U[-3, 3].
With Z ~ N(0, I) the posterior factorises: X3 is a truncated normal (closed form) and (X1, X2) is the Gaussian
N(y, lam^2 I) restricted to C.  For fixed x1 the x2-section of C is [-A, c - B] U [c + B, A] (|x1| < 2.697) or [-A, A]
(A = sqrt(9 - x1^2), c = 0.3, B = sqrt(2.697^2 - x1^2)); the x2-integrals of 1, x2, x2^2 against the normal density are
closed form, the x1-integral uses tanh-sinh quadrature on the panels [-3, -2.697], [-2.697, 2.697], [2.697, 3] (endpoint
square-root singularities) intersected with y1 +- 12 lam, step h = 1/256.  Error estimate: |T(h) - T(2h)|.
T = (tr Cov(X1, X2) + Var(X3)) / lam^2 for the posterior X ~ p(. | X + lam Z = y).

The seed_pilot reference used a 2-D grid of spacing <= lam / 8 (>= 2.5e-4); the crescent is only ~0.006 thick near
x1 = +-0.4, x2 = 2.97, so that grid under-resolves those points at lam_raw >~ 0.05.
"""
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr

import kern

HERE = Path(__file__).resolve().parent
phi = lambda u: np.exp(-u*u/2)/np.sqrt(2*np.pi)
R_IN, C_IN = 2.697, 0.3


def tanh_sinh(a, b, h, T=4.0):
    t = np.arange(-T, T+h/2, h)
    u = np.pi/2*np.sinh(t)
    x = (a+b)/2+(b-a)/2*np.tanh(u)
    w = (b-a)/2*h*np.pi/2*np.cosh(t)/np.cosh(u)**2
    return x, w


def interval_moments(a, b, lam):
    """int_a^b of v^k N(v; 0, lam^2) dv for k = 0, 1, 2 (v = x2 - y2)."""
    al, be = a/lam, b/lam
    pos = al > 0
    m0 = np.where(pos, ndtr(-al)-ndtr(-be), ndtr(be)-ndtr(al))
    pa, pb = phi(al), phi(be)
    m1 = lam*(pa-pb)
    m2 = lam**2*(m0+np.where(np.isfinite(al), al*pa, 0)-np.where(np.isfinite(be), be*pb, 0))
    return m0, m1, m2


def trunc3(y3, lam):
    a, b = (-3-y3)/lam, (3-y3)/lam
    Zn = ndtr(b)-ndtr(a)
    mean = (phi(a)-phi(b))/Zn
    var = 1+(a*phi(a)-b*phi(b))/Zn-mean**2
    return lam**2*var


def ref_point(y, lam, h):
    y1, y2, y3 = y
    M0 = M1a = M1b = M2 = 0.0
    for p0, p1 in [(-3, -R_IN), (-R_IN, R_IN), (R_IN, 3)]:
        q0, q1 = max(p0, y1-12*lam), min(p1, y1+12*lam)
        if q1 <= q0:
            continue
        x1, w = tanh_sinh(q0, q1, h)
        A = np.sqrt(np.clip(9-x1*x1, 0, None))
        inner = np.abs(x1) < R_IN
        B = np.sqrt(np.clip(R_IN**2-x1*x1, 0, None))
        segs = [(-A, np.where(inner, C_IN-B, A)), (np.where(inner, C_IN+B, A), A)]
        g = np.exp(-(x1-y1)**2/(2*lam*lam))*w
        for a, b in segs:
            m0, m1, m2 = interval_moments(a-y2, b-y2, lam)
            M0 += (g*m0).sum(); M1a += (g*(x1-y1)*m0).sum(); M1b += (g*m1).sum(); M2 += (g*((x1-y1)**2*m0+m2)).sum()
    tr12 = M2/M0-(M1a/M0)**2-(M1b/M0)**2
    return (tr12+trunc3(y3, lam))/lam**2


def main():
    key = 'e7__e7_crescent_moon_radius3.0__coefficients'
    x, lam_p, lam, tref = kern.load_points(key)
    T = np.array([[ref_point(x[i, :3], l, 1/256) for l in lam] for i in range(len(x))])
    T2 = np.array([[ref_point(x[i, :3], l, 1/128) for l in lam] for i in range(len(x))])
    err = np.abs(T-T2)
    d = np.abs(T-tref)
    rep = dict(max_quad_err=float(err.max()), max_abs_diff_vs_pilot=float(d.max()), mean_abs_diff_vs_pilot=float(d.mean()),
               n_cells_diff_gt_1e3=int((d > 1e-3).sum()), max_abs_diff_vs_pilot_per_lam=d.max(0).tolist())
    print(json.dumps({k: v for k, v in rep.items() if not k.endswith('per_lam')}, indent=1))
    np.savez_compressed(HERE/'crescent_gauss_ref.npz', T=T, err=err, lam=lam_p, lam_raw=lam, Tref_pilot=tref, report=json.dumps(rep))


if __name__ == '__main__':
    main()
