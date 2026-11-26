"""Exact check of the clean-point expansion J* = P + (lam s_d)^2 H and of the spectral readout, flat support.

X ~ N(0, diag(1, 0.25)) on a 2-plane in R^30 (d = 2), a clean query y = (0.7, -0.3) on the plane, Z ~ unit-variance
Student (beta = 2, nu) or generalized t.  U = (y - X)/lam, X ~ p(. | Y = y); tangent block J = Cov_{X ~ p(.|Y=y)}(U, psi(U))
by 2-D quadrature in u (the normal blocks vanish at a clean point of a flat support).  Compared with
P + sig^2 Hess log p, sig = lam s_d: eigenvalues, tr J - d, tr h(J) - d (h(m) = 3 m^2 - 2 m^3), |J - J^2|_F^2.
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent/'fisher_loss_check'))
import kernel_consts as kc

D, d = 30, 2
var = np.array([1.0, 0.25]); y = np.array([0.7, -0.3])
Hess = -1/var

def run(b, nu, lam):
    s2 = kc.s2_d(b, nu, d)
    v = kc.ratio(kc.M(D+1, b, nu), kc.M(D-1, b, nu))/D      # coordinate variance of the unnormalised kernel
    sc = 1/np.sqrt(v)                                       # z = sc * r-direction
    L = 12*np.sqrt(s2); n = 1601
    g = np.linspace(-L, L, n); U1, U2 = np.meshgrid(g, g, indexing='ij')
    r = np.sqrt(U1**2+U2**2)/sc
    logk = -r**b/b if np.isinf(nu) else -(nu+D)/b*np.log1p(r**b/nu)
    gam = (r**(b-2) if np.isinf(nu) else (nu+D)*r**(b-2)/(nu+r**b))/sc**2      # psi(u) = gam u
    x1, x2 = y[0]-lam*U1, y[1]-lam*U2
    w = np.exp(logk-0.5*(x1**2/var[0]+x2**2/var[1])); w /= w.sum()
    U = np.stack([U1, U2], -1); Ps = U*gam[..., None]
    EU = (w[..., None]*U).sum((0, 1)); EP = (w[..., None]*Ps).sum((0, 1))
    J = np.einsum('ij,ija,ijb->ab', w, U, Ps)-np.outer(EU, EP)
    mu = np.linalg.eigvals(J).real
    sig2 = lam**2*s2
    h = (3*mu**2-2*mu**3).sum()
    return dict(b=b, nu=nu, lam=lam, sig2=sig2, eig=np.sort(mu), eig_pred=np.sort(1+sig2*Hess), tr_err=mu.sum()-d, tr_pred=sig2*Hess.sum(),
                h_err=h-d, h_pred=-3*sig2**2*(Hess**2).sum(), dfc=((J-J@J)**2).sum(), dfc_pred=sig2**2*(Hess**2).sum(),
                asym=abs(J[0, 1]-J[1, 0]))

for b, nu in ((2, np.inf), (2, 3.0), (2, 10.0), (8, 5.0), (4, np.inf)):
    for lam in (0.05, 0.2, 0.5):
        o = run(b, nu, lam)
        print(f"b={b} nu={nu} lam={lam}: sig2={o['sig2']:.2e} eig-1 {o['eig']-1} pred {o['eig_pred']-1} | tr-d {o['tr_err']:+.3e} ({o['tr_pred']:+.3e})"
              f" | trh-d {o['h_err']:+.3e} ({o['h_pred']:+.3e}) | defect {o['dfc']:.3e} ({o['dfc_pred']:.3e}) asym {o['asym']:.1e}")
