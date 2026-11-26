"""Independent checks of the exact posterior code -> exact/check_posteriors.json.

(a) Non-Gaussian sources, quadrature vs Monte Carlo: for sphere4, gaussian4, exp, spiral, spaghetti and sources b2_n2.5,
    b4_n2.5 (+ b3_n5, b8_n3 for the quadrature tasks), 128 draws per (task, source) spread over the draw list, an independent
    self-normalised importance-sampling estimate with the DATA LAW as proposal (X ~ mu, n = 400,000 per draw, weight
    f(|y' - X| / (lam s)); no windows, no node grading) is compared with the stored quadrature v* and s*.  Statistic:
    q = |quad - MC|^2 / tr Var(MC) (expect mean 1 if the difference is MC noise), on the draws with ESS >= 200.
(b) Gaussian source, closed forms: gaussian4 quadrature vs the Gaussian-mixture closed form (stored as vstar_quad); uniform
    Monte Carlo vs the product of truncated normals (scipy.stats.truncnorm), q as above with the MC variance.
"""
import json
import math
import sys

import numpy as np
from scipy.stats import truncnorm

import common as C
import post_mc as PM

N = 400_000
CENTERS2 = np.array([[3., 3.], [-3., -3.], [3., -3.], [-3., 3.]])


def sample_prior(task, n, rng):
    if task == 'sphere4':
        k = rng.integers(0, 4, n); g = rng.standard_normal((n, 6)); g /= np.linalg.norm(g, axis=1, keepdims=True)
        c = np.zeros((n, 6)); c[:, :2] = CENTERS2[k]
        return c+(3.0**(1-k))[:, None]*g
    if task == 'gaussian4':
        k = rng.integers(0, 4, n); c = np.zeros((n, 5)); c[:, :2] = CENTERS2[k]
        return c+(3.0**(-k))[:, None]*rng.standard_normal((n, 5))
    if task == 'exp':
        s = rng.uniform(0, 8, n); th = rng.uniform(0, 2*math.pi, n)
        return np.stack([s-4, 3*np.exp(-s)*np.sin(th), 3*np.exp(-s)*np.cos(th)], 1)
    if task == 'spiral':
        t = rng.uniform(1, 100, n)
        return np.stack([np.sin(t*t)/t, np.cos(t*t)/t], 1)
    th = rng.uniform(0, 2*math.pi, n)
    return np.sin(np.outer(th, np.arange(2, 22)))


def prior_is(task, src, yr, lam, rng):
    a = C.SPAN[task]
    X = sample_prior(task, N, rng)
    out = []
    for i in range(len(yr)):
        rest = (yr[i, a:]**2).sum()
        v = X-yr[i, :a]; d2A = (v*v).sum(1); d2 = d2A+rest; z2 = d2/lam[i]**2
        lw = src.logf_z2(z2); w = np.exp(lw-lw.max()); w /= w.sum()
        gam = src.gamma_z2(z2)
        m = w@X; g0 = w@gam; g1 = (w*gam)@v
        mom = dict(m=m, v2=w@d2A, g0=g0, g1=g1, g2=w@(d2*gam*gam))
        w2 = w*w
        var_m = (w2*((X-m)**2).sum(1)).sum()
        hA = -v*gam[:, None]/lam[i]; hP = gam/lam[i]
        sA = -g1/lam[i]; sP = g0/lam[i]
        var_s = (w2*(((hA-sA)**2).sum(1)+rest*(hP-sP)**2)).sum()
        out.append((mom, var_m, var_s, 1/w2.sum()))
    return out


def main():
    rng = np.random.default_rng(20261121)
    res = {}
    plan = [(t, s) for t in ('sphere4', 'gaussian4', 'exp') for s in ('b2_n2.5', 'b4_n2.5', 'b3_n5', 'b8_n3')]
    plan += [(t, s) for t in ('spiral', 'spaghetti') for s in ('b2_n2.5', 'b4_n2.5')]
    for task, tag in plan:
        ef = C.HERE/'exact'/task/f'{tag}.npz'
        if not ef.exists():
            print('missing', ef); continue
        E = np.load(ef); dr = C.load_draws(task); si = list(dr['sources']).index(tag)
        y, t, yr, lam = C.raw_inputs(dr, si)
        y, t, yr, lam = y.reshape(-1, 30), t.ravel(), yr.reshape(-1, 30), lam.ravel()
        idx = np.linspace(0, len(y)-1, 128).astype(int)
        src = C.Src(tag); c = float(dr['scale'])
        P = prior_is(task, src, yr[idx], lam[idx], rng)
        qv, qs, ess, rv = [], [], [], []
        for j, (mom, var_m, var_s, e) in zip(idx, P):
            mm = {k: np.asarray(v)[None] for k, v in mom.items()}
            vs, ss, fv, fs = C.finalize(mm, src, y[j:j+1], t[j:j+1], yr[j:j+1], lam[j:j+1], c, dr['mean'], C.SPAN[task])
            varv = var_m/c**2/(1-t[j])**2
            ess.append(e)
            qv.append(((vs[0]-E['vstar'][j])**2).sum()/varv); qs.append(((ss[0]-E['sstar'][j])**2).sum()/var_s)
            rv.append(((vs[0]-E['vstar'][j])**2).sum()/E['floor_v'][j])
        ess = np.array(ess); ok = ess >= 200
        qv, qs = np.array(qv), np.array(qs)
        res[f'{task}/{tag}'] = dict(n_draws=int(ok.sum()), t_range_checked=[float(t[idx][ok].min()), float(t[idx][ok].max())] if ok.any() else None,
                                    mean_q_velocity=float(qv[ok].mean()) if ok.any() else None,
                                    mean_q_score=float(qs[ok].mean()) if ok.any() else None,
                                    max_q_velocity=float(qv[ok].max()) if ok.any() else None,
                                    max_q_score=float(qs[ok].max()) if ok.any() else None)
        print(task, tag, res[f'{task}/{tag}'], flush=True)
    # (b) closed forms
    E = np.load(C.HERE/'exact/gaussian4/b2_ninf.npz')
    res['gaussian4/b2_ninf quadrature vs closed form'] = dict(
        max_dv2_over_floor=float((((E['vstar_quad']-E['vstar'])**2).sum(1)/E['floor_v']).max()),
        max_ds2_over_floor=float((((E['sstar_quad']-E['sstar'])**2).sum(1)/E['floor_s']).max()))
    ef = C.HERE/'exact/uniform/b2_ninf.npz'
    if ef.exists():
        E = np.load(ef); dr = C.load_draws('uniform'); si = list(dr['sources']).index('b2_ninf')
        y, t, yr, lam = C.raw_inputs(dr, si)
        y, t, yr, lam = y.reshape(-1, 30), t.ravel(), yr.reshape(-1, 30), lam.ravel()
        yA = yr[:, :20]; rest = (yr[:, 20:]**2).sum(1)
        a, b = (-3-yA)/lam[:, None], (3-yA)/lam[:, None]
        mean = truncnorm.mean(a, b, loc=yA, scale=lam[:, None]); var = truncnorm.var(a, b, loc=yA, scale=lam[:, None])
        v2 = (var+(mean-yA)**2).sum(1)
        mom = dict(m=mean, v2=v2, g0=np.ones(len(y)), g1=mean-yA, g2=v2+rest)
        vs, ss, fv, fs = C.finalize(mom, C.Src('b2_ninf'), y, t, yr, lam, float(dr['scale']), dr['mean'], 20)
        qv = ((vs-E['vstar'])**2).sum(1)/E['var_v']; qs = ((ss-E['sstar'])**2).sum(1)/E['var_s']
        res['uniform/b2_ninf MC vs truncated-normal closed form'] = dict(
            n=len(y), mean_q_velocity=float(qv.mean()), mean_q_score=float(qs.mean()),
            floor_v_rel_diff_median=float(np.median(np.abs(E['floor_v']/fv-1))),
            mean_floor_v_ratio=float(E['floor_v'].mean()/fv.mean()), mean_floor_s_ratio=float(E['floor_s'].mean()/fs.mean()))
        print(res['uniform/b2_ninf MC vs truncated-normal closed form'])
    (C.HERE/'exact'/'check_posteriors.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
