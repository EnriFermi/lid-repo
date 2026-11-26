"""Small-lambda behaviour of the exact LID estimate Full for a general radial noise kernel; checks for BOARD.md, 4k.

Setting. Noise Z has density K(z) proportional to k(|z| / c) on R^D, k the generalized-t profile of the grid,
c = unit_variance_scale(D, beta, nu) (unit coordinate variance). Data X ~ mu, Y = X + lambda Z, and
    Full(y, lambda) = lambda d/dlambda log E_{X ~ mu}[ k(|y - X| / (lambda c)) ] = E[ g(|y - X| / lambda) | Y = y ],
g(v) = -v d/dv log k(v / c) (for the Gaussian Full = E|X - y|^2 / lambda^2).

Claims checked here (derivations in BOARD.md, 4k):
 (T1) flat d-dim support, density p, y on it:  Full = d - lambda^2 s_d^2 C + o(lambda^2), C = -Lap p(y) / p(y),
      s_d^2 = c^2 M(d+1) / (d M(d-1)), M(j) = int_0^inf r^j k(r) dr  (per-coordinate variance of the d-dim slice of K).
 (T2) curved support (sphere S^d of radius R, zonal density): same s_d^2, C = -Lap_M p / p - (2|II|^2 - |H|^2) / 4,
      on S^d: C = d kappa / R^2 + d (d - 2) / (4 R^2) for the von Mises-Fisher density exp(kappa cos theta).
 (T3) s_d^2 over the beta x nu grid; s_d^2 = h(d) / h(D), h(j) = M(j+1) / (j M(j-1)); monotone in nu;
      factorisation s_d^2(beta, nu) = s_d^2(beta, inf) * Gamma ratio; comparison with coordinate kurtosis.
 (T4) Gaussian scale mixtures Z = sigma G, E sigma^2 = 1, at the centre of N(0, I_d):
      Full_G(lambda s_d) <= Full_mix(lambda) <= Full_G(lambda t_D), t_D^2 = E sigma^-D / E sigma^-(D+2).
 (T5) where the global ordering Full_mix >= Full_Gauss fails (off-centre point, gaussian4 law).
 (T6) far structure: share of Full changed by distant data vs the lambda^2 term (toy line + point; gaussian4).
 (T7) slice variance infinite (outside the protocol: D = 2, d = 1, nu = 0.5): rate lambda^(nu + D - d), not lambda^2.
Exact values: 1-D quadrature with mpmath (30 digits) for T1, T2, T6-toy, T7; closed forms + quadrature over the
mixing variable for T4-T6 (Student = Gaussian scale mixture). CPU only, <= 4 processes.
Outputs: tail_characteristic_small_lambda.json (tables), tail_characteristic_small_lambda.png (figure).
"""
import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mpmath as mp
import numpy as np
from scipy import optimize, stats
from scipy.special import logsumexp

sys.path.insert(0, '/home/coder/project/lid-repo/worktrees/lid-gent-flow-20261120')
from models.native_gent import unit_variance_scale   # noqa: E402

HERE = Path(__file__).resolve().parent
D = 30
INF = math.inf
mp.mp.dps = 30
KERNELS = [('Gauss', 2, INF), ('t, ν=3', 2, 3), ('t, ν=5', 2, 5), ('t, ν=30', 2, 30), ('β=4, ν=5', 4, 5),
           ('β=8, ν=3', 8, 3), ('β=8, ν=∞', 8, INF)]
KCOL = dict(zip([k[0] for k in KERNELS], plt.cm.viridis(np.linspace(0, 0.9, len(KERNELS)))))


# ----------------------------------------------------------------------------------------------- shape functionals
def log_M(j, beta, nu, dim=D):
    """log int_0^inf r^j k(r) dr for the standard profile k (k(0) = 1, argument not rescaled by c)."""
    if math.isinf(nu):
        return ((j+1)/beta-1)*math.log(beta)+math.lgamma((j+1)/beta)
    a, b = (j+1)/beta, (nu+dim-j-1)/beta
    if b <= 0:
        return INF
    return (j+1)/beta*math.log(nu)-math.log(beta)+math.lgamma(a)+math.lgamma(b)-math.lgamma(a+b)


def h(j, beta, nu, dim=D):
    """per-coordinate variance of the radial law in R^j with profile k (unscaled)."""
    return math.exp(log_M(j+1, beta, nu, dim)-log_M(j-1, beta, nu, dim))/j


def s2(d, beta, nu, dim=D):
    """slice variance s_d^2 = c^2 M(d+1) / (d M(d-1)) with the unit-variance scale c."""
    c = unit_variance_scale(dim, beta, nu)
    return c*c*h(d, beta, nu, dim)


def s2_factorised(d, beta, nu, dim=D):
    """s_d^2(beta, nu) = s_d^2(beta, inf) * Gamma((nu+D-d-2)/b) Gamma(nu/b) / (Gamma((nu+D-d)/b) Gamma((nu-2)/b))."""
    base = h(d, beta, INF, dim)/h(dim, beta, INF, dim)
    if math.isinf(nu):
        return base
    b = beta
    return base*math.exp(math.lgamma((nu+dim-d-2)/b)+math.lgamma(nu/b)-math.lgamma((nu+dim-d)/b)-math.lgamma((nu-2)/b))


def kurt_coord(beta, nu, dim=D):
    """kurtosis of one coordinate of the radial law: 3 D/(D+2) M(D+3) M(D-1) / M(D+1)^2 (inf if nu <= 4)."""
    if not math.isinf(nu) and nu <= 4:
        return INF
    return 3*dim/(dim+2)*math.exp(log_M(dim+3, beta, nu, dim)+log_M(dim-1, beta, nu, dim)-2*log_M(dim+1, beta, nu, dim))


def disc_moments(p, a2, d, dim=D):
    """two-point (discrete) Gaussian scale mixture sigma^2 in a2 with probs p: s_d^2, t_D^2, kurtosis."""
    p, a2 = np.asarray(p, float), np.asarray(a2, float); m = dim-d
    sd2 = (p*a2**((2-m)/2)).sum()/(p*a2**(-m/2)).sum()
    td2 = (p*a2**(-dim/2)).sum()/(p*a2**(-dim/2-1)).sum()
    return sd2, td2, 3*(p*a2**2).sum()/(p*a2).sum()**2


# ----------------------------------------------------------------------------------- exact Full, 1-D quadratures
def mp_kernel(beta, nu, dim, c):
    """log k(v / c) and g(v) = -v d/dv log k(v / c) as mpmath functions."""
    b = mp.mpf(beta)
    if math.isinf(nu):
        return (lambda v: -(v/c)**b/b), (lambda v: (v/c)**b)
    n = mp.mpf(nu)
    return (lambda v: -(n+dim)/b*mp.log1p((v/c)**b/n)), (lambda v: (n+dim)*(v/c)**b/(n+(v/c)**b))


def ang_avg(d, a):
    """average of exp(a cos(angle)) over the unit sphere S^{d-1}."""
    if a == 0:
        return mp.mpf(1)
    if d == 1:
        return mp.cosh(a)
    q = mp.mpf(d)/2-1
    return mp.gamma(mp.mpf(d)/2)*(a/2)**(-q)*mp.besseli(q, a)


def full_flat(dens, d, x0, lam, beta, nu):
    """Full at a point of a flat d-dim support (in R^30): dens = 'gauss' (N(0, I_d), |y| = x0) or 'quartic'
    (d = 1, p ~ exp(-x^4/4), y = x0). Radial integral over the in-plane offset v = (x - y)/lambda."""
    c = unit_variance_scale(D, beta, nu)
    lk, g = mp_kernel(beta, nu, D, c)
    sd = math.sqrt(s2(d, beta, nu))
    lam, x0 = mp.mpf(lam), mp.mpf(x0)
    if dens == 'gauss':
        ratio = lambda r: mp.exp(-r**2/2)*ang_avg(d, r*x0)            # angular mean of p(y + r w) / p(y)
    else:
        f4 = lambda t: -((x0+t)**4-x0**4)/4
        ratio = lambda r: (mp.exp(f4(r))+mp.exp(f4(-r)))/2
    w = lambda v: v**(d-1)*ratio(lam*v)*mp.exp(lk(v))
    pts = sorted({mp.mpf(0)} | {mp.mpf(sd*2.0**k) for k in range(-3, 7)} | {1/lam, 4/lam})+[mp.inf]
    return mp.quad(lambda v: w(v)*g(v), pts)/mp.quad(w, pts)


def full_sphere(d, R, kappa, lam, beta, nu):
    """Full at the pole of S^d (radius R, in R^30) for the density exp(kappa (cos theta - 1)) w.r.t. the uniform
    measure; chord distance 2 R sin(theta/2)."""
    c = unit_variance_scale(D, beta, nu)
    lk, g = mp_kernel(beta, nu, D, c)
    sd = math.sqrt(s2(d, beta, nu))
    lam, R, kappa = mp.mpf(lam), mp.mpf(R), mp.mpf(kappa)

    def wr(th):
        rho = 2*R*mp.sin(th/2)/lam
        return mp.sin(th)**(d-1)*mp.exp(kappa*(mp.cos(th)-1)+lk(rho)), rho
    pts = sorted({mp.mpf(0), mp.pi} | {mp.mpf(min(float(lam/R)*sd*2.0**k, math.pi)) for k in range(-3, 9)})
    num = mp.quad(lambda t: (lambda a: a[0]*g(a[1]))(wr(t)), pts)
    return num/mp.quad(lambda t: wr(t)[0], pts)


def toy_far(dim, lam, beta, nu, R=3.0, wfar=0.5):
    """mu = (1 - wfar) N(0, 1) on a line (d = 1) + wfar * point mass at distance R off the line, y = 0, in R^dim.
    Returns (d - Full_near, Full - Full_near): the near deviation and the shift caused by the far point."""
    c = unit_variance_scale(dim, beta, nu)
    lk, g = mp_kernel(beta, nu, dim, c)
    sd = math.sqrt(s2(1, beta, nu, dim))
    lam = mp.mpf(lam)
    f = lambda v: mp.exp(-(lam*v)**2/2+lk(v))
    pts = sorted({mp.mpf(0)} | {mp.mpf(sd*2.0**k) for k in range(-3, 7)} | {1/lam, 5/lam})+[mp.inf]
    den = mp.quad(f, pts)
    full_n = mp.quad(lambda v: f(v)*g(v), pts)/den
    Fn = (1-wfar)*lam*2*den/mp.sqrt(2*mp.pi)                        # E over the line of k(|y - X| / (lam c))
    Ff = wfar*mp.exp(lk(mp.mpf(R)/lam))
    pif = Ff/(Fn+Ff)
    return float(1-full_n), float(pif*(g(mp.mpf(R)/lam)-full_n))


def moment_failure(lam, nu=0.5, dim=2):
    """d = 1 line, X ~ N(0, 1), y = 0, profile (1 + r^2/nu)^(-(nu+dim)/2), c = 1 (no unit variance: nu <= 2)."""
    lk, g = mp_kernel(2, nu, dim, 1)
    lam = mp.mpf(lam)
    f = lambda v: mp.exp(-(lam*v)**2/2+lk(v))
    pts = sorted({mp.mpf(0), mp.mpf(1), mp.mpf(10), mp.mpf(100), 1/lam, 10/lam})+[mp.inf]
    return mp.quad(lambda v: f(v)*g(v), pts)/mp.quad(f, pts)


def run(task):
    kind, args = task
    if kind == 'flat':
        dens, d, x0, lam, beta, nu = args
        f = full_flat(dens, d, x0, lam, beta, nu)
        return float(d-f), float((d-f)/mp.mpf(lam)**2)
    if kind == 'sphere':
        d, R, kappa, lam, beta, nu = args
        f = full_sphere(d, R, kappa, lam, beta, nu)
        return float(d-f), float((d-f)/mp.mpf(lam)**2)
    if kind == 'toy':
        return toy_far(*args)
    raise ValueError(kind)


# --------------------------------------------------------------------- Gaussian scale mixtures: closed forms
def w_grid(nu, n=12001, lo=1e-40):
    """log grid over W ~ chi^2_nu (Student: sigma^2 = (nu - 2)/W); returns W and log(density * W)."""
    W = np.exp(np.linspace(np.log(lo), np.log(60*(nu+D)), n))
    return W, stats.chi2(nu).logpdf(W)+np.log(W)


def mix_full(lam, nu, gauss_terms):
    """Full for Student noise = E_{sigma | y}[Full_Gauss(y, lam sigma)]; gauss_terms(tau) -> (log p_Gauss(y; tau), Full_Gauss)."""
    if math.isinf(nu):
        return float(gauss_terms(np.array([lam]))[1][0])
    W, lpw = w_grid(nu)
    lp, fg = gauss_terms(lam*np.sqrt((nu-2)/W))
    a = lpw+lp
    return float(np.exp(logsumexp(a, b=fg)-logsumexp(a)))


def blob_terms(d, x0=0.0, a=None):
    """N(0, diag(a^2)) on a flat d-dim support (default a = 1), point y with |y| = x0 along axis 1 (x0 only for a = 1)."""
    a2 = np.ones(d) if a is None else np.asarray(a, float)**2

    def f(tau):
        t2 = tau[..., None]**2
        lp = -0.5*np.log(a2+t2).sum(-1)-(D-d)*np.log(tau)-0.5*x0**2/(a2[0]+t2[..., 0])
        fg = (a2/(a2+t2)).sum(-1)+x0**2*t2[..., 0]/(a2[0]+t2[..., 0])**2
        return lp, fg
    return f


def full_disc_blob(lam, p, a2, d):
    p, a2 = np.asarray(p, float), np.asarray(a2, float)
    lq = np.log(p)-(D-d)/2*np.log(a2)-d/2*np.log1p(lam**2*a2)
    q = np.exp(lq-lq.max())
    return d*(q/(1+lam**2*a2)).sum()/q.sum()


# gaussian4 law exactly as lid_benchmarks/generators/utils/pca.py::gaussian4_pca: direction k -> centre, std 3^-k
G4 = [((3, 3), 1.0), ((-3, -3), 1/3), ((3, -3), 1/9), ((-3, 3), 1/27)]
SCALE_G4 = 0.8042146563529968                     # protocol lambda = raw lambda / SCALE_G4


def g4_terms(y5, tau):
    t2 = tau**2
    L, A = [], []
    for (cx, cy), s in G4:
        cen = np.array([cx, cy, 0, 0, 0], float); v = s*s+t2
        r2 = ((y5-cen)**2).sum()
        L.append(np.log(0.25)-0.5*r2/v-2.5*np.log(v)-(D-5)*np.log(tau))
        A.append(5*s*s/v+t2*r2/v**2)                 # E|X - y|^2 / tau^2 within the component
    return np.stack(L), np.stack(A)


def g4_full(y5, lam, nu, kstar=None):
    """Full at y (protocol lambda). With kstar: also the near deviation 5 - Full_single (component kstar alone)
    and the shift caused by the other three components, Full - Full_single = pi_far (A_far - Full_single)."""
    lr = lam*SCALE_G4
    if math.isinf(nu):
        L, A = g4_terms(y5, np.array([lr])); lpw = np.zeros(1)
    else:
        W, lpw = w_grid(nu)
        L, A = g4_terms(y5, lr*np.sqrt((nu-2)/W))
    LL = L+lpw[None]
    full = float(np.exp(logsumexp(LL, b=A)-logsumexp(LL)))
    if kstar is None:
        return full
    far = [j for j in range(4) if j != kstar]
    l_all, l_far, l_near = logsumexp(LL), logsumexp(LL[far]), logsumexp(LL[kstar])
    a_far = np.exp(logsumexp(LL[far], b=A[far])-l_far)
    f_single = np.exp(logsumexp(LL[kstar], b=A[kstar])-l_near)
    dev_near = np.exp(logsumexp(LL[kstar], b=5-A[kstar])-l_near)      # y at the centre: 5 - A >= 0
    log10_shift = (l_far-l_all)/math.log(10)+math.log10(abs(a_far-f_single))
    return full, float(dev_near), float(log10_shift)


# ------------------------------------------------------------------------------------------------------- main
def predicted_C(case):
    kind = case[0]
    if kind == 'gauss':
        return case[1]-case[2]**2
    if kind == 'quartic':
        x = case[2]; return 3*x**2-x**6
    d, R, kappa = case[1:]
    return d*kappa/R**2+d*(d-2)/(4*R**2)


def main():
    out = {}
    pool = Pool(4)

    # T1 / T2: tables at lambda = 1e-3, 1e-4
    flat_cases = [('gauss', 1, 0.0), ('gauss', 1, 0.5), ('gauss', 1, 1.0), ('gauss', 1, 2.0), ('gauss', 2, 0.0),
                  ('gauss', 2, 1.0), ('gauss', 2, 2.0), ('quartic', 1, 1.0)]
    sph_cases = [('sphere', 1, 1.0, 0.0), ('sphere', 1, 0.5, 0.0), ('sphere', 1, 1.0, 1.0), ('sphere', 2, 1.0, 0.0),
                 ('sphere', 4, 1.0, 0.0)]
    tasks, keys = [], []
    for case in flat_cases+sph_cases:
        for name, beta, nu in KERNELS:
            for lam in (1e-3, 1e-4):
                kind = 'sphere' if case[0] == 'sphere' else 'flat'
                tasks.append((kind, (case[0], case[1], case[2], lam, beta, nu) if kind == 'flat' else (*case[1:], lam, beta, nu)))
                keys.append((case, name, beta, nu, lam))
    res = pool.map(run, tasks)
    rows = {}
    for (case, name, beta, nu, lam), (_, a) in zip(keys, res):
        d = case[1]
        r = rows.setdefault((case, name), dict(case=str(case), kernel=name, d=d, s2=s2(d, beta, nu), C=predicted_C(case)))
        r['pred'] = r['s2']*r['C']; r[f'meas_{lam:g}'] = a
    out['T1_T2_small_lambda'] = list(rows.values())
    print('\nT1/T2: lim (d - Full)/lambda^2 : predicted s_d^2 C vs measured at lambda = 1e-3, 1e-4')
    for r in rows.values():
        print(f"  {r['case']:<28} {r['kernel']:<10} s2={r['s2']:.5f} C={r['C']:+.4f} pred={r['pred']:+.8f} "
              f"1e-3: {r['meas_0.001']:+.8f} 1e-4: {r['meas_0.0001']:+.8f}")

    # T3: shape functionals over the grid
    grid = []
    for beta in (2, 3, 4, 8):
        for nu in (2.5, 3, 5, 10, 30, INF):
            row = dict(beta=beta, nu=nu, kurt=kurt_coord(beta, nu))
            for d in (1, 2, 5):
                row[f's2_d{d}'] = s2(d, beta, nu)
                assert abs(s2_factorised(d, beta, nu)/row[f's2_d{d}']-1) < 1e-10
                if beta == 2 and not math.isinf(nu):
                    assert abs(row[f's2_d{d}']/((nu-2)/(nu+D-d-2))-1) < 1e-10
            grid.append(row)
    for beta in (2, 3, 4, 8):                       # strictly increasing in nu inside each beta row
        vals = [r['s2_d1'] for r in grid if r['beta'] == beta]
        assert all(x < y for x, y in zip(vals, vals[1:]))
    gg = {beta: s2(1, beta, INF) for beta in (1, 1.5, 2, 3, 4, 8)}
    out['T3_grid'] = grid; out['T3_generalized_gaussian_s2_d1'] = gg
    print('\nT3: s_d^2 (D = 30) and coordinate kurtosis over the grid; ball: s_d^2 = (D+2)/(d+2)')
    for r in grid:
        print(f"  beta={r['beta']} nu={r['nu']}: s2(d=1)={r['s2_d1']:.4f} (shift {r['s2_d1']**-0.5:.3f}), "
              f"s2(d=2)={r['s2_d2']:.4f}, s2(d=5)={r['s2_d5']:.4f}, kurtosis={r['kurt']:.3f}")
    print('  generalized Gaussian (nu = inf), s2(d=1):', {k: round(v, 4) for k, v in gg.items()})

    # T4: Gaussian scale mixtures at the blob centre: sandwich and half-point
    t4 = []
    lam_g = np.exp(np.linspace(-7, 7, 300))
    for d in (1, 5):
        for nu in (2.5, 3, 5, 10, 30):
            sd2, td2 = (nu-2)/(nu+D-d-2), (nu-2)/(nu+D)
            f = blob_terms(d)
            F = np.array([mix_full(l, nu, f) for l in lam_g])
            lh = optimize.brentq(lambda l: mix_full(l, nu, f)-d/2, 0.05, 200)
            t4.append(dict(law=f'Student nu={nu}', d=d, inv_sd=sd2**-0.5, lam_half=lh, inv_tD=td2**-0.5,
                           min_lower_margin=float((F-d/(1+lam_g**2*sd2)).min()), min_upper_margin=float((d/(1+lam_g**2*td2)-F).min())))
    for name, (p, a2) in [('two-point A: sigma^2 in {0.8, 20.8}, p = {0.99, 0.01}', ([0.99, 0.01], [0.8, 20.8])),
                          ('two-point B: sigma^2 in {0.5, 1.5}, p = {0.5, 0.5}', ([0.5, 0.5], [0.5, 1.5]))]:
        sd2, td2, kurt = disc_moments(p, a2, 1)
        F = np.array([full_disc_blob(l, p, a2, 1) for l in lam_g])
        lh = optimize.brentq(lambda l: full_disc_blob(l, p, a2, 1)-0.5, 0.05, 200)
        t4.append(dict(law=name, d=1, kurt=kurt, inv_sd=sd2**-0.5, lam_half=lh, inv_tD=td2**-0.5,
                       min_lower_margin=float((F-1/(1+lam_g**2*sd2)).min()), min_upper_margin=float((1/(1+lam_g**2*td2)-F).min())))
    # anisotropic centre N(0, diag(1, 0.1^2, 0.01^2)), d = 3, Student nu = 3
    a = np.array([1.0, 0.1, 0.01]); nu = 3; sd2, td2 = (nu-2)/(nu+D-3-2), (nu-2)/(nu+D)
    F = np.array([mix_full(l, nu, blob_terms(3, a=a)) for l in lam_g])
    gl = lambda t2: (a**2/(a**2+t2)).sum()
    t4.append(dict(law='Student nu=3, centre of N(0, diag(1, 0.1^2, 0.01^2))', d=3,
                   min_lower_margin=float(min(Fi-gl(l**2*sd2) for Fi, l in zip(F, lam_g))),
                   min_upper_margin=float(min(gl(l**2*td2)-Fi for Fi, l in zip(F, lam_g)))))
    out['T4_scale_mixtures'] = t4
    print('\nT4: scale mixtures, blob centre: lambda(Full = d/2) in [1/s_d, 1/t_D]; margins of the sandwich (>= 0)')
    for r in t4:
        print('  ', {k: (round(v, 4) if isinstance(v, float) and abs(v) > 1e-3 else v) for k, v in r.items()})

    # T5: failures of the global ordering Full_mix >= Full_Gauss
    lam5 = np.exp(np.linspace(np.log(1e-3), np.log(100), 90))
    t5 = {}
    for x0 in (0.0, 2.0):
        f = blob_terms(1, x0=x0)
        dl = np.array([mix_full(l, 3, f)-mix_full(l, INF, f) for l in lam5])
        t5[f'blob d=1 |y|={x0}, nu=3'] = dict(lam=lam5.tolist(), diff=dl.tolist(), min=float(dl.min()), lam_at_min=float(lam5[dl.argmin()]))
    for k in range(4):
        (cx, cy), s = G4[k]; y5 = np.array([cx, cy, 0, 0, 0], float)
        for nu in (3, 5):
            dl = np.array([g4_full(y5, l, nu)-g4_full(y5, l, INF) for l in lam5])
            t5[f'gaussian4 centre std {s:.4g}, nu={nu}'] = dict(lam=lam5.tolist(), diff=dl.tolist(), min=float(dl.min()),
                                                               lam_at_min=float(lam5[dl.argmin()]),
                                                               full_G_at_min=g4_full(y5, lam5[dl.argmin()], INF))
    out['T5_ordering_failures'] = t5
    print('\nT5: min over lambda of Full_t - Full_Gauss (negative = global ordering fails)')
    for kk, v in t5.items():
        print(f"  {kk}: min {v['min']:+.4f} at lambda {v['lam_at_min']:.3g}")

    # T6: far structure
    lam6 = np.exp(np.linspace(np.log(3e-3), np.log(60), 70))
    t6 = {}
    for k in (0, 3):
        (cx, cy), s = G4[k]; y5 = np.array([cx, cy, 0, 0, 0], float)
        for nu in (2.5, 3, 5, 30, INF):
            sd = math.sqrt(s2(5, 2, nu))
            recs = [g4_full(y5, l, nu, kstar=k) for l in lam6]
            dev = np.array([r[1] for r in recs]); lsh = np.array([r[2] for r in recs])
            ratio = lsh-np.log10(dev)
            i10 = int(np.argmax(dev > 0.5)); i3 = int(np.argmax(ratio > -3)) if ratio.max() > -3 else None
            t6[f'gaussian4 centre std {s:.4g}, nu={nu}'] = dict(
                lam=lam6.tolist(), log10_ratio=ratio.tolist(), s5=sd, lam_near10=float(lam6[i10]),
                log10_ratio_at_near10=float(ratio[i10]), lam_ratio_1e3=None if i3 is None else float(lam6[i3]),
                eff_raw_scale_ratio_1e3=None if i3 is None else float(lam6[i3]*SCALE_G4*sd))
    toy_tasks, toy_keys = [], []
    lam_toy = np.exp(np.linspace(np.log(1e-2), np.log(3), 24))
    for dim, nu in [(3, 2.5), (3, 5), (3, INF), (30, 2.5), (30, INF)]:
        for l in lam_toy:
            toy_tasks.append(('toy', (dim, float(l), 2, nu))); toy_keys.append((dim, nu))
    tres = pool.map(run, toy_tasks)
    for dim, nu in dict.fromkeys(toy_keys):
        vals = [r for kk, r in zip(toy_keys, tres) if kk == (dim, nu)]
        dev = np.array([v[0] for v in vals]); sh = np.array([v[1] for v in vals])
        with np.errstate(divide='ignore'):
            ratio = np.log10(np.abs(sh))-np.log10(dev)
        t6[f'toy line+point R=3, D={dim}, nu={nu}'] = dict(lam=lam_toy.tolist(), log10_ratio=ratio.tolist(),
                                                          s1=math.sqrt(s2(1, 2, nu, dim)))
    out['T6_far_structure'] = t6
    print('\nT6: far structure, log10[(Full - Full_near) / (d - Full_near)]')
    for kk, v in t6.items():
        if kk.startswith('gaussian4'):
            print(f"  {kk}: near dev = 10% at lambda {v['lam_near10']:.3g} (log10 ratio there {v['log10_ratio_at_near10']:.1f}); "
                  f"ratio > 1e-3 from lambda {v['lam_ratio_1e3']}, i.e. raw lambda * s_5 = {v['eff_raw_scale_ratio_1e3']}")
        else:
            sel = [0, 6, 12, 18, 23]
            print(f"  {kk}: " + ', '.join(f"lam={v['lam'][i]:.3g}: {v['log10_ratio'][i]:.1f}" for i in sel))

    # T7: slice variance infinite
    nu7, dim7 = mp.mpf('0.5'), 2; al = nu7+dim7-1
    A = nu7**((nu7+dim7)/2); m0 = mp.sqrt(nu7)*mp.beta(mp.mpf(1)/2, (nu7+1)/2)
    pred7 = al*A*2**(-al/2)*mp.gamma(-al/2)/m0
    t7 = []
    for lam in (1e-2, 1e-4, 1e-6, 1e-8):
        fl = moment_failure(lam)
        t7.append(dict(lam=lam, over_lam_alpha=float((fl-1)/mp.mpf(lam)**al), over_lam2=float((fl-1)/mp.mpf(lam)**2)))
    out['T7_moment_failure'] = dict(alpha=float(al), predicted_limit=float(pred7), rows=t7)
    print(f'\nT7: D = 2, d = 1, nu = 0.5: (Full - 1)/lambda^{float(al)} -> {float(pred7):.6f}')
    for r in t7:
        print('  ', r)

    # curves for the figure
    lam_a = np.exp(np.linspace(np.log(1e-3), np.log(10), 25))
    ca = pool.map(run, [('flat', ('gauss', 1, 0.0, float(l), b, n)) for _, b, n in KERNELS for l in lam_a])
    curves_a = {name: [ca[i*len(lam_a)+j][1] for j in range(len(lam_a))] for i, (name, _, _) in enumerate(KERNELS)}
    bcases = [('gauss', 1, 0.0), ('gauss', 1, 0.5), ('gauss', 1, 2.0), ('gauss', 2, 1.0), ('quartic', 1, 1.0),
              ('sphere', 1, 1.0, 0.0), ('sphere', 1, 1.0, 1.0), ('sphere', 4, 1.0, 0.0)]
    bkern = [KERNELS[0], KERNELS[1], KERNELS[6]]
    xb = np.exp(np.linspace(np.log(1e-3), np.log(0.5), 14))           # lambda * s_d
    btasks, bkeys = [], []
    for case in bcases:
        for name, beta, nu in bkern:
            sd = math.sqrt(s2(case[1], beta, nu))
            for x in xb:
                lam = float(x/sd)
                if case[0] == 'sphere':
                    btasks.append(('sphere', (*case[1:], lam, beta, nu)))
                else:
                    btasks.append(('flat', (case[0], case[1], case[2], lam, beta, nu)))
                bkeys.append((case, name))
    cb = pool.map(run, btasks)
    pool.close()
    curves_b = {}
    for (case, name), (dev, _), x in zip(bkeys, cb, np.tile(xb, len(bcases)*len(bkern))):
        curves_b.setdefault((case, name), []).append(dev/(x**2*predicted_C(case)))
    lam_c = np.exp(np.linspace(np.log(1e-2), np.log(100), 200))
    curves_c = {nu: [mix_full(l, nu, blob_terms(1)) for l in lam_c] for nu in (3, 5)}
    out['curves'] = dict(lam_a=lam_a.tolist(), a=curves_a, xb=xb.tolist(),
                         b={f'{c}|{n}': v for (c, n), v in curves_b.items()})
    (HERE/'tail_characteristic_small_lambda.json').write_text(json.dumps(out, indent=1, default=float))

    # ------------------------------------------------------------------------------------------------ figure
    fig, ax = plt.subplots(2, 3, figsize=(20, 11.5))
    a0 = ax[0, 0]
    for name, beta, nu in KERNELS:
        a0.loglog(lam_a, curves_a[name], color=KCOL[name], lw=2, label=f'{name}  (d·s_d² = {s2(1, beta, nu):.3g})')
        a0.axhline(s2(1, beta, nu), color=KCOL[name], ls='--', lw=1)
    a0.set_xlabel('λ (unit coordinate variance)'); a0.set_ylabel('(d − Full) / λ²')
    a0.set_title('(a) centre of X ~ N(0, 1), d = 1, D = 30: (d − Full)/λ² → d·s_d²\n(dashed = prediction, C = d)', fontsize=10.5)
    a0.legend(fontsize=8.5, loc='lower left'); a0.grid(alpha=0.25, which='both')

    a1 = ax[0, 1]
    ccol = plt.cm.viridis(np.linspace(0, 0.92, len(bcases)))
    clab = {('gauss', 1, 0.0): 'flat N(0,1), y = 0 (C = 1)', ('gauss', 1, 0.5): 'flat N(0,1), y = 0.5 (C = 0.75)',
            ('gauss', 1, 2.0): 'flat N(0,1), y = 2 (C = −3)', ('gauss', 2, 1.0): 'flat N(0, I_2), |y| = 1 (C = 1)',
            ('quartic', 1, 1.0): 'flat p ∝ exp(−x⁴/4), y = 1 (C = 2)', ('sphere', 1, 1.0, 0.0): 'circle R = 1, uniform (C = −1/4)',
            ('sphere', 1, 1.0, 1.0): 'circle R = 1, von Mises κ = 1 (C = 3/4)', ('sphere', 4, 1.0, 0.0): 'S⁴, R = 1, uniform (C = 2)'}
    lsty = {bkern[0][0]: '-', bkern[1][0]: '--', bkern[2][0]: ':'}
    for col, case in zip(ccol, bcases):
        for name, _, _ in bkern:
            a1.semilogx(xb, curves_b[(case, name)], color=col, ls=lsty[name], lw=1.8,
                        label=clab[case] if name == bkern[0][0] else None)
    for name in lsty:
        a1.plot([], [], color='0.3', ls=lsty[name], label=f'kernel: {name}')
    a1.axhline(1, color='0.5', lw=0.8)
    a1.set_ylim(0.0, 2.0); a1.set_xlabel('λ·s_d  (in-plane noise scale)')
    a1.set_ylabel('(d − Full) / (λ² s_d² C)')
    a1.set_title('(b) one formula for flat, off-centre, non-Gaussian and curved supports:\nall → 1 as λ·s_d → 0 (kernel enters only via s_d)', fontsize=10.5)
    a1.legend(fontsize=7.3, loc='upper left', ncol=1); a1.grid(alpha=0.25, which='both')

    a2 = ax[0, 2]
    for nu, col in zip((3, 5), plt.cm.viridis([0.15, 0.55])):
        sd2, td2 = (nu-2)/(nu+D-3), (nu-2)/(nu+D)
        a2.semilogx(lam_c, curves_c[nu], color=col, lw=2.5, label=f'Student ν = {nu}, exact')
        a2.semilogx(lam_c, 1/(1+lam_c**2*sd2), color=col, ls='--', lw=1.2, label=f'Gauss at λ·s_d (lower bound), 1/s_d = {sd2**-0.5:.2f}')
        a2.semilogx(lam_c, 1/(1+lam_c**2*td2), color=col, ls=':', lw=1.2, label=f'Gauss at λ·t_D (upper bound), 1/t_D = {td2**-0.5:.2f}')
    a2.semilogx(lam_c, 1/(1+lam_c**2), color='0.4', lw=1.5, label='Gauss')
    a2.set_xlabel('λ'); a2.set_ylabel('Full / d')
    a2.set_title('(c) Gaussian scale mixtures, centre of N(0, 1), d = 1, D = 30:\nFull_G(λ s_d) ≤ Full_mix(λ) ≤ Full_G(λ t_D) for all λ (proved)', fontsize=10.5)
    a2.legend(fontsize=8, loc='lower left'); a2.grid(alpha=0.25, which='both')

    a3 = ax[1, 0]
    sel = [('blob d=1 |y|=0.0, nu=3', 'blob centre, ν = 3 (≥ 0, proved)'), ('blob d=1 |y|=2.0, nu=3', 'blob, |y| = 2 (C < 0), ν = 3'),
           ('gaussian4 centre std 0.1111, nu=3', 'gaussian4, centre of std-1/9 comp., ν = 3'),
           ('gaussian4 centre std 0.03704, nu=5', 'gaussian4, centre of std-1/27 comp., ν = 5')]
    for (kk, lab), col in zip(sel, plt.cm.viridis(np.linspace(0, 0.85, len(sel)))):
        a3.semilogx(t5[kk]['lam'], t5[kk]['diff'], color=col, lw=2, label=lab)
    a3.axhline(0, color='0.5', lw=0.8); a3.set_yscale('symlog', linthresh=1e-3)
    a3.set_xlabel('λ (protocol units)'); a3.set_ylabel('Full_t − Full_Gauss')
    a3.set_title('(d) the global ordering Full_mix ≥ Full_Gauss holds at a blob centre only:\nfails off-centre (small λ) and on the gaussian4 law (λ ≈ 5)', fontsize=10.5)
    a3.legend(fontsize=8.5, loc='lower left'); a3.grid(alpha=0.25, which='both')

    a4 = ax[1, 1]
    nus = np.r_[np.exp(np.linspace(np.log(2.05), np.log(2000), 120))]
    bcol = dict(zip((2, 3, 4, 8), plt.cm.viridis(np.linspace(0, 0.85, 4))))
    for beta in (2, 3, 4, 8):
        for d, ls in ((1, '-'), (5, '--')):
            a4.loglog(nus, [s2(d, beta, n)**-0.5 for n in nus], color=bcol[beta], ls=ls, lw=2,
                      label=f'β = {beta}, d = {d}' if d == 1 else f'β = {beta}, d = 5 (dashed)')
            a4.plot([3000], [s2(d, beta, INF)**-0.5], marker='>', color=bcol[beta], ms=6)
    meas = [(2, 3, 5.61), (2, 5, 3.34), (8, 3, 0.65), (8, 5, 0.48), (8, 10, 0.40), (8, 3000, 0.31)]
    for i, (beta, nu, v) in enumerate(meas):
        a4.plot(nu, v, 'o', mfc='none', mec='k', ms=7, label='mid-curve shift λ(Full = d/2)/λ_G (exact, d = 1)' if i == 0 else None)
    a4.axhline(1, color='0.5', lw=0.8)
    a4.set_xlabel('ν  (▸ at right edge: ν = ∞)'); a4.set_ylabel('small-λ shift 1/s_d  (> 1: right of Gauss)')
    a4.set_title('(e) shift 1/s_d over the grid, D = 30: grows as ν falls (proved);\nβ = 8 is left of Gauss for ν ≥ 3 despite a power tail: the tail alone does not decide', fontsize=10.5)
    a4.legend(fontsize=7.5, loc='upper right', ncol=2); a4.grid(alpha=0.25, which='both')

    a5 = ax[1, 2]
    gsel = [('gaussian4 centre std 1, nu=2.5', 'ν = 2.5'), ('gaussian4 centre std 1, nu=3', 'ν = 3'),
            ('gaussian4 centre std 1, nu=5', 'ν = 5'), ('gaussian4 centre std 1, nu=30', 'ν = 30'),
            ('gaussian4 centre std 1, nu=inf', 'ν = ∞ (Gauss)')]
    for (kk, lab), col in zip(gsel, plt.cm.viridis(np.linspace(0, 0.9, len(gsel)))):
        v = t6[kk]
        a5.semilogy(np.array(v['lam'])*SCALE_G4*v['s5'], 10**np.clip(v['log10_ratio'], -300, 5), color=col, lw=2,
                    label=f'gaussian4 (D = 30, d = 5), {lab}')
    tsel = [('toy line+point R=3, D=3, nu=2.5', 'D = 3, ν = 2.5'), ('toy line+point R=3, D=30, nu=2.5', 'D = 30, ν = 2.5'),
            ('toy line+point R=3, D=3, nu=inf', 'ν = ∞ (any D)')]
    for (kk, lab), col in zip(tsel, plt.cm.viridis([0.0, 0.45, 0.9])):
        v = t6[kk]
        a5.semilogy(np.array(v['lam'])*v['s1'], 10**np.clip(np.nan_to_num(v['log10_ratio'], neginf=-300), -300, 5),
                    color=col, ls='--', lw=1.8, label=f'line + point at R = 3, {lab}')
    a5.axhline(1, color='0.5', lw=0.8); a5.set_ylim(1e-40, 1e3); a5.set_xlim(1e-2, 6)
    a5.set_xscale('log')
    a5.set_xlabel('λ·s_d in data units (gaussian4: raw coefficients)')
    a5.set_ylabel('|Full − Full_near| / |d − Full_near|')
    a5.set_title('(f) far structure vs the λ² term: polynomial leak is visible in D = 3,\nnegligible in D = 30 (gaussian4, centre of the std-1 component)', fontsize=10.5)
    a5.legend(fontsize=7.8, loc='lower right'); a5.grid(alpha=0.25, which='both')

    fig.suptitle('Small-λ limit of the exact LID estimate for radial noise: Full = d − λ² s_d² C + o(λ²); the kernel enters only '
                 'through the slice variance s_d² (unit coordinate variance)', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(HERE/'tail_characteristic_small_lambda.png', dpi=120)
    print(HERE/'tail_characteristic_small_lambda.png')


if __name__ == '__main__':
    main()
