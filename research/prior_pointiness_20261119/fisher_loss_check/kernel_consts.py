"""Kernel constants of the radial generalized t on R^D (D = 30), unit coordinate variance.
k(r) = (1 + r^b/nu)^(-(nu+D)/b), nu = inf: exp(-r^b/b).  M(j) = int_0^inf r^j k(r) dr (log-grid quadrature, r up to e^60
for finite nu, up to 60 for nu = inf).
  s_d^2 = h(d)/h(D), h(j) = M(j+1)/(j M(j-1))            (slice variance on a d-plane, unit-variance kernel)
  I     = v E[g^2 r^2]/D, v = M(D+1)/(D M(D-1)), g = -k'/(r k)   (per-coordinate Fisher information, unit variance)
"""
import numpy as np

D = 30


def _logk(r, b, nu):
    return -r**b/b if np.isinf(nu) else -(nu+D)/b*np.log1p(r**b/nu)


def _grid(b, nu):
    hi = np.log(60.0) if np.isinf(nu) else 60.0
    u = np.linspace(-14, hi, 40001)
    return u, np.exp(u)


def _int(f_log, u):
    m = f_log.max()
    return m, np.trapezoid(np.exp(f_log-m), u)


def M(j, b, nu, extra=None):
    u, r = _grid(b, nu)
    lw = (j+1)*u+_logk(r, b, nu)
    if extra is not None:
        lw = lw+extra(r)
    m, s = _int(lw, u)
    return m, s           # value = exp(m) * s


def ratio(a, b_):
    return np.exp(a[0]-b_[0])*a[1]/b_[1]


def s2_d(b, nu, d):
    h = lambda j: ratio(M(j+1, b, nu), M(j-1, b, nu))/j
    return h(d)/h(D)


def fisher_I(b, nu):
    v = ratio(M(D+1, b, nu), M(D-1, b, nu))/D
    if np.isinf(nu):
        lg2r2 = lambda r: 2*(b-1)*np.log(r)                    # g^2 r^2 = r^(2b-2)
    else:
        lg2r2 = lambda r: 2*np.log(nu+D)+2*(b-1)*np.log(r)-2*np.log(nu+r**b)
    Eg = ratio(M(D-1, b, nu, extra=lg2r2), M(D-1, b, nu))
    return v*Eg/D


def s2_student(nu, d):
    return 1.0 if np.isinf(nu) else (nu-2)/(nu+D-d-2)


def I_student(nu):
    return 1.0 if np.isinf(nu) else nu*(nu+D)/((nu-2)*(nu+D+2))
