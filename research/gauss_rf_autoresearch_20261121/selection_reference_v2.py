"""Corrected exact Gaussian-source references (Response T and Full F) for spiral, spaghetti and crescent, on the
selection set (256 holdout rows) AND on the first 256 test rows.

Why: the seed_pilot quadrature is too coarse for spiral (lam >= 11.7, <= 3e-4), spaghetti (node stepping on the
closed curve, <= 0.028 at lam 0.33-1.98) and crescent (misses the ~0.006-thick tips, <= 0.133) - found by the
trace_exact/ agent. Code below = copies of trace_exact/curves.py (spiral, spaghetti: 1-D midpoint rule over the curve
parameter, stride from H_FRAC = 0.4, window e^-60, periodic stride rule for spaghetti) and trace_exact/
crescent_gauss_ref.py (semi-analytic, tanh-sinh in x1, closed-form x2 sections), Gaussian source only, extended to
also return Full = E|X - y|^2 / lam^2 (all 30 coordinates; T = tr Cov(X | y) / lam^2).
uniform, gaussian4, sphere4 (closed forms) and exp (closed form in theta + 2e6-node quadrature in s) keep the
seed_pilot code values (results/selection_reference.npz; test: exact_reference.npz rows 0..255).
Checks printed: T on the 256 test rows vs trace_exact/<task>.npz Gaussian T (and crescent_gauss_ref.npz).
Writes results/reference_v2.npz with keys <short>__{sel,test}__{T,F,err}, and lam.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import ndtr

HERE = Path(__file__).resolve().parent
TE = Path('/home/coder/project/lid-repo/paper/notes/prior_pointiness_20261119/gent_grid_winner/trace_exact')
GRID = TE.parent
dev = 'cuda'; f64 = torch.float64
H_FRAC = 0.4
Z_ONE = math.sqrt(2.0)          # Gaussian: f = exp(-r^2/2) drops by 1 nat at |z| = sqrt(2)
Z_CUT = math.sqrt(120.0)        # ... by e^-60 at |z| = sqrt(120)


def build(task):
    if task == 'spiral':
        N = 80_000_000
        t = (torch.arange(N, dtype=f64, device=dev)+0.5)*(99/N)+1
        G = torch.stack([torch.sin(t*t)/t, torch.cos(t*t)/t], 1); del t
        return G, 2.3*99/N, N//1_000_000, None
    N = 20_000_000
    th = (torch.arange(N, dtype=f64, device=dev)+0.5)*(2*math.pi/N)
    G = torch.empty(N, 20, dtype=f64, device=dev)
    for i in range(20):
        G[:, i] = torch.sin((i+2)*th)
    del th
    allowed = np.array([k for k in range(1, N//2+1) if (N//2) % k == 0 and k <= N//100_000])
    return G, 57.6*2*math.pi/N, N//100_000, allowed


def tf(w_log, Dv, d2, rest, lam):
    w = torch.softmax(w_log, 0)
    A = (w*d2).sum()                       # E |X - y|^2 (incl. inactive coordinates)
    m = w@Dv                               # E D (active coordinates)
    return float((A-(m*m).sum()-rest)/lam**2), float(A/lam**2)


def curve_ref(task, x, lam):
    G, gap, st_max, allowed = build(task)
    a = G.shape[1]; n, L = len(x), len(lam)
    T = np.zeros((n, L)); F = np.zeros((n, L)); err = np.zeros((n, L))
    G2 = (G*G).sum(1)
    for i in range(n):
        q = torch.as_tensor(x[i, :a], dtype=f64, device=dev)
        rest = float((x[i, a:]**2).sum())
        d2_all = (G2-2*(G@q)+(q*q).sum()).clamp_min(0)
        for j, l in enumerate(lam):
            st = min(st_max, max(1, int(H_FRAC*l*Z_ONE/gap)))
            if allowed is not None:
                st = int(allowed[allowed <= st].max())
            d2s = d2_all[::st]
            dmin = float(d2s.min())
            # window around the nearest node (y may be slightly off the curve for no row here; holdout rows lie on it)
            pos = torch.nonzero(d2s <= dmin+(l*Z_CUT)**2).squeeze(1)
            if len(pos) < 16:
                raise RuntimeError(f'{task} point {i} lam {l}: only {len(pos)} nodes in window')
            Dv = G[pos*st]-q
            d2 = (Dv*Dv).sum(1)+rest
            logw = -d2/(2*l*l)
            T[i, j], F[i, j] = tf(logw, Dv, d2, rest, l)
            ev = (pos % 2) == 0
            T2, _ = tf(logw[ev], Dv[ev], d2[ev], rest, l)
            err[i, j] = abs(T[i, j]-T2)
    del G; torch.cuda.empty_cache()
    return T, F, err


# ---- crescent (copy of trace_exact/crescent_gauss_ref.py, + Full)
phi = lambda u: np.exp(-u*u/2)/np.sqrt(2*np.pi)
R_IN, C_IN = 2.697, 0.3


def tanh_sinh(a, b, h, Tm=4.0):
    t = np.arange(-Tm, Tm+h/2, h)
    u = np.pi/2*np.sinh(t)
    x = (a+b)/2+(b-a)/2*np.tanh(u)
    w = (b-a)/2*h*np.pi/2*np.cosh(t)/np.cosh(u)**2
    return x, w


def interval_moments(a, b, lam):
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
    return lam**2*var, lam*mean


def crescent_point(y, lam, h, rest):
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
    v3, dm3 = trunc3(y3, lam)
    return (tr12+v3)/lam**2, (M2/M0+v3+dm3**2+rest)/lam**2


def crescent_ref(x, lam):
    n, L = len(x), len(lam)
    T = np.zeros((n, L)); F = np.zeros((n, L)); err = np.zeros((n, L))
    for i in range(n):
        rest = float((x[i, 3:]**2).sum())
        for j, l in enumerate(lam):
            T[i, j], F[i, j] = crescent_point(x[i, :3], l, 1/256, rest)
            T2, _ = crescent_point(x[i, :3], l, 1/128, rest)
            err[i, j] = abs(T[i, j]-T2)
    return T, F, err


SCALE = {'spiral': 0.018260465934872627, 'spaghetti': 0.5773063898086548, 'crescent': 0.5523034334182739}
NAMES = {'spiral': 'spiral', 'spaghetti': 'spaghetti', 'crescent': 'crescent'}
TAGS = {'spiral': 'e1__e1_spiral_pca__coefficients', 'spaghetti': 'e8__e8_spaghetti_pca__coefficients',
        'crescent': 'e7__e7_crescent_moon_radius3.0__coefficients'}


def main():
    sel = np.load(HERE/'results/selection_reference.npz')
    tr = np.load(GRID/'ref/trace_reference.npz')
    ex = np.load(Path('/home/coder/project/lid-repo/paper/notes/prior_pointiness_20261119/seed_pilot/exact_reference.npz'))
    out = {}
    for task in ('crescent', 'spaghetti', 'spiral'):
        t0 = time.time()
        name = NAMES[task]
        lam = sel[f'{name}__lam']; lr = lam*SCALE[task]
        assert np.array_equal(lam, tr[f'{TAGS[task]}__lam'])
        xs = np.asarray(sel[f'{name}__x'], dtype=np.float64)
        xt = np.asarray(tr[f'{TAGS[task]}__x'], dtype=np.float64)
        f = crescent_ref if task == 'crescent' else (lambda x, l: curve_ref(task, x, l))
        Ts, Fs, es = f(xs, lr)
        Tt, Ft, et = f(xt, lr)
        chk = np.load(TE/('crescent_gauss_ref.npz' if task == 'crescent' else f'{task}.npz'))
        if task == 'crescent':
            Tte = chk['T']
        else:
            Tte = chk['T'][list(chk['sources']).index('b2_ninf')]
        rep = dict(task=task, seconds=round(time.time()-t0), max_quad_err_sel=float(es.max()), max_quad_err_test=float(et.max()),
                   test_T_vs_trace_exact_max=float(np.abs(Tt-Tte).max()),
                   test_T_vs_pilot_max=float(np.abs(Tt-ex[f'{name}__Tref'][:256]).max()),
                   test_F_vs_pilot_max=float(np.abs(Ft-ex[f'{name}__Fref'][:256]).max()),
                   sel_T_vs_pilotcode_max=float(np.abs(Ts-sel[f'{name}__Tref']).max()),
                   sel_F_vs_pilotcode_max=float(np.abs(Fs-sel[f'{name}__Fref']).max()),
                   max_rest_sel=float((xs[:, 3 if task == 'crescent' else (2 if task == 'spiral' else 20):]**2).sum(1).max()))
        print(json.dumps(rep), flush=True)
        out.update({f'{task}__sel__T': Ts, f'{task}__sel__F': Fs, f'{task}__sel__err': es,
                    f'{task}__test__T': Tt, f'{task}__test__F': Ft, f'{task}__test__err': et,
                    f'{task}__report': json.dumps(rep)})
        np.savez_compressed(HERE/'results/reference_v2.npz', lam=lam, **out)
    print('written', HERE/'results/reference_v2.npz')


if __name__ == '__main__':
    main()
