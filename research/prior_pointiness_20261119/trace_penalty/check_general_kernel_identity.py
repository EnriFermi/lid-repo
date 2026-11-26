"""Check, for non-Gaussian noise k with psi = -grad log k, Y = X + lam Z, U = (Y - X)/lam:
  (1) J(y) = d/dy E_{X~p(.|Y=y)}[X] = Cov_{X~p(.|Y=y)}(U, psi(U))
  (2) with imperfect heads qh = q + dq (posterior mean), sh = E[psi(Z)|y] + ds (score head), the per-sample target
      (Z - (y - qh)/lam) (psi(Z) - sh)^T has posterior mean J - (dq/lam) ds^T  (second order in head errors).
Toy: X uniform on 7 random atoms in R^3 (weighted), exact posterior over atoms; J by central finite differences."""
import numpy as np
rng = np.random.default_rng(1); D = 3
atoms = rng.normal(size=(7, D)); w = rng.random(7); w /= w.sum()
def logk(u, beta, nu):
    r = np.linalg.norm(u, axis=-1)
    return -r**beta/beta if nu is None else -(nu+D)/beta*np.log1p(r**beta/nu)
def psi(u, beta, nu):
    r = np.linalg.norm(u, axis=-1, keepdims=True)
    return r**(beta-2)*u if nu is None else (nu+D)*r**(beta-2)*u/(nu+r**beta)
def post(y, lam, beta, nu):
    U = (y-atoms)/lam; lp = np.log(w)+logk(U, beta, nu); p = np.exp(lp-lp.max()); return p/p.sum(), U
for beta, nu in [(2, None), (8, None), (8, 5.0), (2, 2.5), (4, 3.0)]:
    lam = 0.7; y = rng.normal(size=D); h = 1e-5
    q = lambda yy: post(yy, lam, beta, nu)[0] @ atoms
    Jfd = np.stack([(q(y+h*e)-q(y-h*e))/(2*h) for e in np.eye(D)], 1)
    p, U = post(y, lam, beta, nu); P = psi(U, beta, nu)
    Jid = np.einsum('a,ai,aj->ij', p, U, P) - np.outer(p@U, p@P)
    dq, ds = 0.05*rng.normal(size=D), 0.05*rng.normal(size=D)
    qh, sh = p@atoms + dq, p@P + ds
    T = np.einsum('a,ai,aj->ij', p, U-(y-qh)/lam, P-sh)
    print(f'beta={beta} nu={nu}: max|J_fd - Cov(U,psi)| = {np.abs(Jfd-Jid).max():.1e}; '
          f'max|E target - J| = {np.abs(T-Jfd).max():.1e}; max|E target - (J - (dq/lam) ds^T)| = {np.abs(T-(Jfd-np.outer(dq/lam, ds))).max():.1e}')
