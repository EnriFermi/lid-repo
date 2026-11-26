"""Exact posterior moments by deterministic quadrature for sphere4, gaussian4 and exp (generic noisy points y).

Data laws in raw PCA coefficients (seed_pilot/exact_reference.py), c_k = (+-3, +-3, 0, ...), k = 0..3 in the order
(3,3), (-3,-3), (3,-3), (-3,3):
  sphere4   : 1/4 each uniform on the sphere of radius R_k = 3^(1-k) in R^6 around c_k
  gaussian4 : 1/4 each N(c_k, 9^(-k) I_5)
  exp       : s ~ U[0, 8], th ~ U[0, 2 pi), X = (s - 4, 3 e^-s sin th, 3 e^-s cos th)
Kernel f(sqrt(|y'_A - x|^2 + rest) / (lam s)) (common.py).  Reductions (radial symmetry around y'_A):
  sphere4   : x - c_k = R (cos th e + sin th v), e = (y'_A - c_k) / rho, v uniform on the orthogonal unit sphere; density of th
              proportional to sin^4 th; |y'_A - x|^2 = (rho - R)^2 + 4 R rho sin^2(th / 2).  1-D Gauss-Legendre in th, sinh-graded
              around th = 0 (core width from the one-nat kernel increment), window where f > e^-60 f(nearest point).
  gaussian4 : polar coordinates around y'_A, x = y'_A + r w, w uniform on S^4.  With u = -w . e (e from c_k to y'_A) the
              Gaussian factor is exp(-(rho^2 + r^2) / (2 sigma^2) + kappa u), kappa = r rho / sigma^2, and the S^4 measure is
              proportional to (1 - u^2) du, so the angular integral is closed-form:
                  A0(kappa) = int_{-1}^{1} e^{kappa u} (1 - u^2) du = 4 (kappa cosh kappa - sinh kappa) / kappa^3,
                  E[u | r] = A0'(kappa) / A0(kappa);  E[x - y'_A | r] = -r E[u | r] e.
              1-D composite Gauss-Legendre in r: union of 48 geometric panels from r_lo (first width 0.02 min(kernel core,
              sigma)) and 32 uniform panels over rho +- 8 sigma, 8 nodes per panel; r in [max(0, rho - 11 sigma), rho + 11 sigma]
              (Gaussian factor > e^-60 of its peak) cut by the kernel window.
              Gaussian source: closed form (Gaussian mixture data, Gaussian noise).
  exp       : u = th - phi_y in [0, pi]; nearest surface point by a 1-D search over s (same azimuth); 2-D Gauss-Legendre in
              (s, u), both sinh-graded (s around the nearest point, u around 0), u-window per s node.
Every routine takes the resolution n; the driver estimates the quadrature error from the rule at n / 2.
"""
import math

import numpy as np

from common import gl, graded, logsumexp, softmax

CENTERS2 = np.array([[3., 3.], [-3., -3.], [3., -3.], [-3., 3.]])
LOG_SPHERE_NORM = math.log(3*math.pi/8)       # int_0^pi sin^4


def _centers(p):
    c = np.zeros((4, p)); c[:, :2] = CENTERS2
    return c


def _combine(logm, parts, yA):
    """logm (B, K); parts: 'ax' axial E[X_A - y'_A | k] (B, K), 'v2', 'g0', 'g1ax', 'g2' (B, K); 'e' (B, K, p)."""
    P = softmax(logm, 1)
    e = parts['e']
    m = yA+(P[..., None]*parts['ax'][..., None]*e).sum(1)
    g1 = (P[..., None]*parts['g1ax'][..., None]*e).sum(1)
    return dict(m=m, v2=(P*parts['v2']).sum(1), g0=(P*parts['g0']).sum(1), g1=g1, g2=(P*parts['g2']).sum(1))


def _wmoments(lw, axis):
    """normalised weights along axis (and log mass)."""
    lm = logsumexp(lw, axis)
    w = np.exp(lw-np.expand_dims(np.where(np.isfinite(lm), lm, 0.0), axis))
    return w, lm


def sphere4(src, yr, lam, n=256):
    p, K = 6, 4
    yA, rest = yr[:, :p], (yr[:, p:]**2).sum(1)
    c = _centers(p); R = 3.0**(1-np.arange(K))
    dv = yA[:, None, :]-c[None]
    rho = np.linalg.norm(dv, axis=-1); rho_s = np.maximum(rho, 1e-300)
    e = dv/rho_s[..., None]
    d2min = (rho-R)**2+rest[:, None]
    if src.ball:
        d2min_all = d2min.min(1, keepdims=True)
        W2, _ = src.window(np.broadcast_to(d2min_all, d2min.shape), lam[:, None])
        core = np.maximum(W2-d2min, 1e-300)
    else:
        W2, core = src.window(d2min, lam[:, None])
    cosmin = (rho**2+R**2+rest[:, None]-W2)/(2*R*rho_s)
    thmax = np.arccos(np.clip(cosmin, -1, 1))
    thc = np.minimum(np.sqrt(core/(R*rho_s)), np.maximum(thmax, 1e-300))
    if src.ball:
        thc = np.maximum(thmax, 1e-300)
    th, wt = graded(np.zeros_like(thmax), thmax, np.maximum(thc, 1e-300), n)
    sh = np.sin(th/2)
    d2A = (rho-R)[..., None]**2+4*(R*rho)[..., None]*sh*sh
    d2 = d2A+rest[:, None, None]
    z2 = d2/lam[:, None, None]**2
    with np.errstate(divide='ignore'):
        lw = np.log(wt)+4*np.log(np.sin(th))+src.logf_z2(z2)
    lw = np.where(np.isfinite(lw), lw, -np.inf)
    w, lm = _wmoments(lw, 2)
    logm = lm+math.log(1/K)-LOG_SPHERE_NORM
    cs = np.cos(th)
    gam = src.gamma_z2(z2)
    parts = dict(ax=R*(w*cs).sum(2)-rho, v2=(w*d2A).sum(2), g0=(w*gam).sum(2),
                 g1ax=R*(w*cs*gam).sum(2)-rho*(w*gam).sum(2), g2=(w*d2*gam*gam).sum(2), e=e)
    return _combine(logm, parts, yA)


def gaussian4_closed(yr, lam):
    """Gaussian source, closed form: posterior over components and N(mu_k, tau_k^2 I_5) within."""
    p, K = 5, 4
    yA, rest = yr[:, :p], (yr[:, p:]**2).sum(1)
    c = _centers(p); s2 = 9.0**(-np.arange(K))
    l2 = lam[:, None]**2
    tot = s2[None]+l2                                                   # (B, K)
    dv = yA[:, None, :]-c[None]
    logm = math.log(1/K)-2.5*np.log(2*math.pi*tot)-(dv*dv).sum(-1)/(2*tot)
    P = softmax(logm, 1)
    mu = c[None]+(s2[None]/tot)[..., None]*dv                           # (B, K, p)
    tau2 = s2[None]*l2/tot
    m = (P[..., None]*mu).sum(1)
    dmu = mu-yA[:, None, :]
    v2 = (P*((dmu*dmu).sum(-1)+p*tau2)).sum(1)
    return dict(m=m, v2=v2, g0=np.ones(len(yr)), g1=m-yA, g2=v2+rest)


def _logA0_Eu(k):
    """log A0(kappa), E[u] = A0'(kappa) / A0(kappa), kappa >= 0."""
    small = k < 0.5
    ks = np.where(small, k, 0.0); kl = np.where(small, 1.0, k)
    k2 = ks*ks
    # A0 / 4 = sum_{n>=1} 2n kappa^(2n-2) / (2n+1)!;  A0' / 4 = sum_{n>=2} 2n (2n-2) kappa^(2n-3) / (2n+1)!
    S0 = np.zeros_like(ks); S1 = np.zeros_like(ks)
    for nn in range(7, 0, -1):
        cf = 2*nn/math.factorial(2*nn+1)
        S0 = S0*k2+cf
    for nn in range(8, 1, -1):
        cf = 2*nn*(2*nn-2)/math.factorial(2*nn+1)
        S1 = S1*k2+cf
    S1 = S1*ks
    la_s = math.log(4)+np.log(S0); eu_s = S1/S0
    em = np.exp(-2*kl)
    den = (kl-1)+(kl+1)*em
    la_l = kl+np.log(2/kl**3)+np.log(den)
    eu_l = kl*(1-em)/den-3/kl
    return np.where(small, la_s, la_l), np.where(small, eu_s, eu_l)


def gaussian4(src, yr, lam, n=8):
    """n = Gauss-Legendre nodes per panel."""
    if src.gaussian and n is None:
        return gaussian4_closed(yr, lam)
    p, K = 5, 4
    N1, N2 = 48, 32
    yA, rest = yr[:, :p], (yr[:, p:]**2).sum(1)
    c = _centers(p); sig = 3.0**(-np.arange(K))
    dv = yA[:, None, :]-c[None]
    rho = np.linalg.norm(dv, axis=-1); e = dv/np.maximum(rho, 1e-300)[..., None]
    Gw = math.sqrt(2*60.0)*sig
    rlo = np.maximum(rho-Gw, 0.0); rhi = rho+Gw
    d2min = rlo**2+rest[:, None]
    if src.ball:
        W2, _ = src.window(np.broadcast_to(d2min.min(1, keepdims=True), d2min.shape), lam[:, None])
        core = np.maximum(W2-d2min, 1e-300)
    else:
        W2, core = src.window(d2min, lam[:, None])
    rhi = np.maximum(np.minimum(rhi, np.sqrt(np.maximum(W2-rest[:, None], 0))), rlo)
    wk = np.sqrt(rlo**2+core)-rlo
    w0 = 0.02*np.minimum(wk, sig)
    w0 = np.maximum(np.minimum(w0, (rhi-rlo)/N1), 1e-300)
    q = np.exp(np.log1p((rhi-rlo)/w0)/N1)
    j = np.arange(N1+1)
    geo = rlo[..., None]+w0[..., None]*(q[..., None]**j-1)
    geo[..., -1] = rhi
    ulo = np.clip(rho-8*sig, rlo, rhi); uhi = np.clip(rho+8*sig, rlo, rhi)
    uni = ulo[..., None]+(uhi-ulo)[..., None]*np.arange(N2+1)/N2
    bp = np.sort(np.concatenate([geo, uni], -1), -1)
    bp = np.clip(bp, rlo[..., None], rhi[..., None])
    a, b = bp[..., :-1], bp[..., 1:]                                     # (B, K, NP)
    xg, wg = gl(n)
    r = (a[..., None]+(b-a)[..., None]*(xg+1)/2).reshape(*a.shape[:2], -1)
    wt = ((b-a)[..., None]/2*wg).reshape(*a.shape[:2], -1)
    s2 = sig**2
    kap = r*rho[..., None]/s2[:, None]
    la0, eu = _logA0_Eu(kap)
    z2 = (r*r+rest[:, None, None])/lam[:, None, None]**2
    with np.errstate(divide='ignore'):
        lw = (np.log(wt)+4*np.log(r)+src.logf_z2(z2)-(rho[..., None]**2+r*r)/(2*s2[:, None])+la0)
    lw = np.where(np.isfinite(lw), lw, -np.inf)
    w, lm = _wmoments(lw, 2)
    logm = lm+math.log(1/K)+math.log(2*math.pi**2)-2.5*np.log(2*math.pi*s2)
    gam = src.gamma_z2(z2)
    reu = r*eu
    parts = dict(ax=-(w*reu).sum(2), v2=(w*r*r).sum(2), g0=(w*gam).sum(2), g1ax=-(w*reu*gam).sum(2),
                 g2=(w*(r*r+rest[:, None, None])*gam*gam).sum(2), e=e)
    return _combine(logm, parts, yA)


def _exp_nearest(sy, rho):
    """argmin over s in [0, 8] of (s - s_y)^2 + (rho - 3 e^-s)^2: coarse grid then two local refinements."""
    s = np.linspace(0, 8, 801)
    h = (s[None]-sy[:, None])**2+(rho[:, None]-3*np.exp(-s[None]))**2
    i = h.argmin(1); best = s[i]; step = 8/800
    for _ in range(3):
        ss = np.clip(best[:, None]+step*np.linspace(-1, 1, 41)[None], 0, 8)
        h = (ss-sy[:, None])**2+(rho[:, None]-3*np.exp(-ss))**2
        best = ss[np.arange(len(sy)), h.argmin(1)]; step = step/20
    hmin = (best-sy)**2+(rho-3*np.exp(-best))**2
    return best, hmin


def exp_task(src, yr, lam, n=(128, 96)):
    ns, nu_ = n
    B = len(yr)
    sy = yr[:, 0]+4; rho = np.hypot(yr[:, 1], yr[:, 2]); rest = (yr[:, 3:]**2).sum(1)
    ehat = np.stack([yr[:, 1], yr[:, 2]], 1)/np.maximum(rho, 1e-300)[:, None]
    ss, hmin = _exp_nearest(sy, rho)
    d2min = hmin+rest
    W2, core = src.window(d2min, lam)
    WA = np.sqrt(np.maximum(W2-rest, 0))
    lo = np.clip(sy-WA, 0, 8)-ss; hi = np.clip(sy+WA, 0, 8)-ss
    lo = np.minimum(lo, 0); hi = np.maximum(hi, 0)
    rs = 3*np.exp(-ss)
    wcs = np.maximum(np.sqrt(core/(1+rs*rs)), 1e-300)
    if src.ball:
        wcs = np.maximum(hi-lo, 1e-300)
    ds, wsn = graded(lo, hi, wcs, ns)                                     # (B, ns)
    s = ss[:, None]+ds
    r = 3*np.exp(-s)
    dsy = s-sy[:, None]
    cosmin = (r*r+rho[:, None]**2+dsy**2+rest[:, None]-W2[:, None])/(2*r*np.maximum(rho, 1e-300)[:, None])
    umax = np.arccos(np.clip(cosmin, -1, 1))                              # (B, ns)
    wu = np.sqrt(core[:, None]/np.maximum(r*rho[:, None], 1e-300))
    wu = np.maximum(np.minimum(wu, np.maximum(umax, 1e-300)), 1e-300)
    if src.ball:
        wu = np.maximum(umax, 1e-300)
    u, wun = graded(np.zeros_like(umax), umax, wu, nu_)                  # (B, ns, nu)
    shu = np.sin(u/2)
    d2A = dsy[..., None]**2+(r-rho[:, None])[..., None]**2+4*(r*rho[:, None])[..., None]*shu*shu
    d2 = d2A+rest[:, None, None]
    z2 = d2/lam[:, None, None]**2
    with np.errstate(divide='ignore'):
        lw = np.log(wsn[..., None]*wun)+src.logf_z2(z2)
    lw = np.where(np.isfinite(lw), lw, -np.inf)
    lm = logsumexp(lw.reshape(B, -1), 1)
    w = np.exp(lw-np.where(np.isfinite(lm), lm, 0)[:, None, None])
    gam = src.gamma_z2(z2)
    rc = r[..., None]*np.cos(u)
    dsb = dsy[..., None]
    E_ds = (w*dsb).sum((1, 2)); E_rc = (w*rc).sum((1, 2))
    m = np.stack([yr[:, 0]+E_ds, *(yr[:, 1:3]+((E_rc-rho)[:, None]*ehat)).T], 1)
    g0 = (w*gam).sum((1, 2))
    g1 = np.stack([(w*dsb*gam).sum((1, 2)), *(((w*rc*gam).sum((1, 2))-rho*g0)[:, None]*ehat).T], 1)
    return dict(m=m, v2=(w*d2A).sum((1, 2)), g0=g0, g1=g1, g2=(w*d2*gam*gam).sum((1, 2)))
