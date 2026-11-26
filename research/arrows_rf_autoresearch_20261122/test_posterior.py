"""Gates G0 and G2 for gent_posterior.py (model-free; no training).

G0: Gaussian cell (beta = 2, nu = inf). New analytic parts (shipped path and the general mean-field solver forced on the
    Gaussian law) vs the current common.pixel_posterior / Head(precond='pixel') formula, fp32, both heads and the gate, on
    val images at the 9 loss times and 2000 random t.
G2: correctness of the one-dimensional reduction on the same prior family restricted to D pixels.
    Random variables: pixel subset I ~ uniform without replacement from the 3072 coordinates (D < 3072; all for D = 3072);
    X ~ pi_I (the fitted pixel prior on I) or X = a val image (D = 3072 only); Z ~ the cell's D-dimensional unit-variance
    law (safe_gent_noise); u = X + lam Z.
    Exact posterior means E_{X' ~ p(. | u)}[X'] and E[psi(Z) | u] by importance sampling from a mixture of tilted product
    measures (weights depend on x only through Q = |u - x|^2), M draws per u; for Student cells also by the exact
    Gaussian-scale-mixture quadrature over S (checks the sampler).
    Reported per (cell, D, lam), averaged over trials:
      eps_m(method) = E[|m_method - m_exact|^2] / E[|m_exact - X|^2]
      eps_s(method) = E[|s_method - s_exact|^2] / E[|s_exact - psi(Z)|^2]
    for method = mean-field (new) and Gaussian (current), with the Monte Carlo floor E[|m_A - m_B|^2]/4 / E[|m_exact - X|^2]
    (two half-samples) and the effective sample size.

  python -u -B test_posterior.py g0
  python -u -B test_posterior.py g2 --mode scan       (9 cells, D = 8, 32, 128, 512)
  python -u -B test_posterior.py g2 --mode full3072   (all 24 non-Gaussian cells + ball, D = 3072, real and prior X)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time

import numpy as np
import torch

import common as C
import gent_posterior as GP

sys.path.insert(0, str(C.REPO/'paper/notes/prior_pointiness_20261119/gent_grid_winner'))
from safe_noise import safe_gent_noise  # noqa: E402
from models.native_gent import kernel_score  # noqa: E402

DEV = 'cuda'
LAMS = [(1-t)/t for t in (0.99, 0.9, 0.7, 0.5, 0.3, 0.1, 0.01)]


def fitted_prior(data):
    m = C.build({'kind': 'unet', 'ch': 8, 'nres': 1, 'norm': 'rms', 'precond': 'pixel'}).to(DEV)
    m.fit_prior(data['fit'])
    return m.prior


def as64(prior):
    return GP.SimpleNamespace(**{k: getattr(prior, k).double() for k in ('zero', 'probability', 'positive_mean',
                                                                           'positive_variance')})


# ----------------------------------------------------------------------------- G0
def g0(data):
    prior = fitted_prior(data)
    fam = GP.Family('2', 'inf')
    x = data['val'][:1000].reshape(1000, -1)
    g = torch.Generator(device=DEV); g.manual_seed(1)
    rows = []
    ts = [torch.full((1000,), float(t), device=DEV) for t in C.LOSS_T]
    ts.append(C.TIME_MIN+(1-C.TIME_MIN)*torch.rand(1000, device=DEV, generator=g))
    worst = dict(v=0., s=0., gate=0., v_forced=0., s_forced=0., gate_forced=0.)
    for t in ts:
        z = torch.randn(x.shape, device=DEV, generator=g)
        tt = t[:, None]
        y = tt*x+(1-tt)*z
        lam = ((1-tt)/tt).clamp_min(1e-4); u = y/tt
        m0, g0_ = C.pixel_posterior(prior, u, lam)
        zh = (u-m0)/lam
        v_old, s_old = m0-zh, zh
        for tag, force in (('', False), ('_forced', True)):
            m1, s1, gt1, tau = GP.analytic(prior, fam, u, lam, force_solver=force)
            v_new = m1-(u-m1)/lam
            worst['v'+tag] = max(worst['v'+tag], float((v_new-v_old).abs().max()))
            worst['s'+tag] = max(worst['s'+tag], float((s1-s_old).abs().max()))
            worst['gate'+tag] = max(worst['gate'+tag], float((gt1-g0_).abs().max()))
            if force:
                rows.append(float((tau-1).abs().max()))
    out = dict(max_abs_diff=worst, max_abs_tau_minus_1_forced=max(rows), n_images=1000, times='9 loss times + 1000 random',
               passed=all(v <= 1e-6 for v in worst.values()))
    print(json.dumps(out, indent=1))
    (C.HERE/'g0.json').write_text(json.dumps(out, indent=1))


# ----------------------------------------------------------------------------- exact references (float64)
def pixel_tilt(p, u, v):
    """Per-pixel tilted posterior pieces for noise variance v (broadcast): occ, pos, pv, logZ_i."""
    total = p.positive_variance+v
    la = torch.log1p(-p.probability)-p.zero.new_tensor(0)-(u-p.zero).square()/(2*v)
    lb = p.probability.log()+.5*(v.log()-total.log())-(u-p.positive_mean).square()/(2*total)
    logz = torch.logaddexp(la, lb)
    occ = torch.exp(lb-logz)
    gain = p.positive_variance/total
    pos = p.positive_mean+gain*(u-p.positive_mean)
    return occ, pos, gain*v, logz


def gsm_exact(p, fam, u, lam):
    """Student (beta = 2, finite nu): exact E[X | u], E[psi(Z) | u] by quadrature over S ~ InvGamma(nu/2, (nu-2)/2)."""
    a_, b_ = fam.nu/2, (fam.nu-2)/2
    D = u.shape[-1]

    def logpost(eta):                                   # eta (G,) -> (G,)
        s = eta.exp()[:, None]
        v = lam**2*s
        total = p.positive_variance+v
        la = torch.log1p(-p.probability)-.5*torch.log(2*math.pi*v)-(u-p.zero).square()/(2*v)
        lb = p.probability.log()-.5*torch.log(2*math.pi*total)-(u-p.positive_mean).square()/(2*total)
        return torch.logaddexp(la, lb).sum(-1)-a_*eta-b_*torch.exp(-eta)
    coarse = torch.linspace(-16, 16, 641, device=u.device, dtype=u.dtype)
    lp = torch.cat([logpost(c) for c in coarse.split(64)])
    keep = coarse[lp > lp.max()-60]
    lo, hi = float(keep.min())-0.1, float(keep.max())+0.1
    eta = torch.linspace(lo, hi, 4001, device=u.device, dtype=u.dtype)
    lp = torch.cat([logpost(c) for c in eta.split(256)])
    w = torch.softmax(lp, 0)
    m = torch.zeros(D, dtype=u.dtype, device=u.device); s = torch.zeros_like(m)
    for c, wc in zip(eta.split(256), w.split(256)):
        sv = c.exp()[:, None]
        occ, pos, _, _ = pixel_tilt(p, u, lam**2*sv)
        mm = p.zero+occ*(pos-p.zero)
        m += (wc[:, None]*mm).sum(0)
        s += (wc[:, None]*(u-mm)/(lam*sv)).sum(0)
    return m, s


def is_exact(p, fam, u, lam, tau_c, n_eff, M, gen, chunk_elems=2**25):
    """Importance sampling from a mixture of tilted product measures around tau_c (float64). Returns m, s, mA, mB, ess."""
    D = u.shape[-1]
    w = float(np.clip(2*math.sqrt(2/max(n_eff, 1.0)), 0.02, 1.5))
    deltas = torch.linspace(-3*w, 3*w, 13, device=u.device, dtype=u.dtype)
    taus = torch.cat([tau_c*deltas.exp(), torch.tensor([tau_c*1e-3], device=u.device, dtype=u.dtype)])
    a = torch.cat([torch.full((13,), 0.98/13, device=u.device, dtype=u.dtype), torch.tensor([0.02], device=u.device,
                                                                                               dtype=u.dtype)])
    v = (lam**2/taus)[:, None]                                         # (J, 1)
    occ, pos, pv, logz = pixel_tilt(p, u[None], v)                     # (J, D)
    Lam = logz.sum(1)                                                  # log E_pi exp(-tau Q / 2 lam^2)
    Mc = max(256, chunk_elems//D)
    lw_all, X_sum = [], []
    accum = None
    lws, sx, ss, sxA, sxB = [], [], [], [], []
    for start in range(0, M, Mc):
        mc = min(Mc, M-start)
        comp = torch.multinomial(a, mc, replacement=True, generator=gen)
        o = torch.rand((mc, D), device=u.device, dtype=u.dtype, generator=gen) < occ[comp]
        xg = pos[comp]+pv[comp].sqrt()*torch.randn((mc, D), device=u.device, dtype=u.dtype, generator=gen)
        X = torch.where(o, xg, p.zero.expand(mc, D))
        Q = (u-X).square().sum(1)
        lmix = torch.logsumexp(a.log()[None]-taus[None]*Q[:, None]/(2*lam**2)-Lam[None], 1)
        lk = fam.log_k(Q/lam**2)
        lws.append(lk-lmix)
        kap = None if fam.ball else fam.kappa(Q/lam**2)
        sx.append(X); ss.append(None if fam.ball else kap[:, None]*(u-X)/lam)
        if len(sx)*mc*D > 2**27:                                       # reduce now to bound memory
            accum = _reduce(accum, lws, sx, ss); lws, sx, ss = [], [], []
    accum = _reduce(accum, lws, sx, ss)
    lmax, S0, SX, SS, SXA, S0A, SXB, S0B, S2 = accum
    m = SX/S0; mA = SXA/S0A; mB = SXB/S0B
    s = None if fam.ball else SS/S0
    ess = float(S0**2/S2)
    return m, s, mA, mB, ess


def _reduce(acc, lws, sx, ss):
    lw = torch.cat(lws); X = torch.cat(sx)
    S = None if ss[0] is None else torch.cat(ss)
    lmax = lw.max()
    if acc is not None:
        lmax = torch.maximum(lmax, acc[0])
    wv = torch.exp(lw-lmax)
    par = torch.arange(len(lw), device=lw.device) % 2 == 0
    new = [lmax, wv.sum(), (wv[:, None]*X).sum(0), None if S is None else (wv[:, None]*S).sum(0),
           (wv[par][:, None]*X[par]).sum(0), wv[par].sum(), (wv[~par][:, None]*X[~par]).sum(0), wv[~par].sum(),
           wv.square().sum()]
    if acc is None:
        return new
    sc = torch.exp(acc[0]-lmax)
    out = [lmax]
    for i in range(1, 9):
        if new[i] is None:
            out.append(None); continue
        f = sc**2 if i == 8 else sc
        out.append(acc[i]*f+new[i])
    return out


def mf64(p, fam, u, lam):
    """Mean-field (new) analytic parts in float64 for one u (D,)."""
    m, s, gate, tau = GP.analytic(p, fam, u[None], torch.tensor([[lam]], dtype=u.dtype, device=u.device))
    return m[0], s[0], float(tau)


def gauss64(p, u, lam):
    m, _ = C.pixel_posterior(p, u[None], torch.tensor([[lam]], dtype=u.dtype, device=u.device))
    return m[0], ((u[None]-m)/lam)[0]


ALL_CELLS = [(b, n) for b in ('2', '3', '4', '8') for n in ('2.5', '3', '5', '10', '30', 'inf')
             if not (b == '2' and n == 'inf')]+[('inf', 'inf')]


def g2(data, quick=False, mode='scan'):
    prior = as64(fitted_prior(data))
    cells = [('2', '2.5'), ('2', '10'), ('3', '3'), ('4', '5'), ('4', 'inf'), ('8', '2.5'), ('8', '30'), ('8', 'inf'),
             ('inf', 'inf')]
    Ds = [8, 32, 128, 512, 3072]
    trials = {8: 96, 32: 96, 128: 64, 512: 32, 3072: 16}
    Ms = {8: 2**17, 32: 2**17, 128: 2**17, 512: 2**16, 3072: 2**16}
    lams = LAMS
    out_name = 'g2_scan.json'
    if mode == 'full3072':
        cells = ALL_CELLS; Ds = [3072]; trials = {3072: 16}; out_name = 'g2_full3072.json'
    elif mode == 'scan':
        Ds = [8, 32, 128, 512]
    if quick:
        out_name = 'g2_quick.json'
        cells = [('2', '2.5'), ('8', 'inf'), ('inf', 'inf')]; Ds = [32, 3072]; trials = {32: 16, 3072: 6}
        lams = [LAMS[1], LAMS[3], LAMS[5]]
    val = data['val'].reshape(len(data['val']), -1).double()
    rows = []
    gen = torch.Generator(device=DEV); gen.manual_seed(7)
    t_all = time.time()
    for b, n in cells:
        for D in Ds:
            fam = GP.Family(b, n, D)
            for li, lam in enumerate(lams):
                acc = dict(bayes_m=0., mf_m=0., ga_m=0., mc_m=0., bayes_s=0., mf_s=0., ga_s=0., mc_s=0., gsm_m=0.,
                           gsm_s=0., ess=[], tau=[], n=0)
                sub = {tag: dict(bayes_m=0., mf_m=0., ga_m=0., bayes_s=0., mf_s=0., ga_s=0.) for tag in ('real', 'prior')}
                for k in range(trials[D]):
                    if D < 3072:
                        idx = torch.randperm(3072, generator=gen, device=DEV)[:D]
                        p = GP.sub_prior(prior, idx)
                        o = torch.rand(D, device=DEV, dtype=torch.float64, generator=gen) < p.probability
                        X = torch.where(o, p.positive_mean+p.positive_variance.sqrt()
                                        * torch.randn(D, device=DEV, dtype=torch.float64, generator=gen), p.zero)
                    else:
                        p = prior
                        X = val[k] if k % 2 == 0 else None
                        if X is None:
                            o = torch.rand(D, device=DEV, dtype=torch.float64, generator=gen) < p.probability
                            X = torch.where(o, p.positive_mean+p.positive_variance.sqrt()
                                            * torch.randn(D, device=DEV, dtype=torch.float64, generator=gen), p.zero)
                    gz = torch.randn((1, D), device=DEV, dtype=torch.float64, generator=gen)
                    Z = safe_gent_noise(gz, fam.beta, fam.nu, gen)[0]
                    psi = None if fam.ball else kernel_score(Z[None], fam.beta, fam.nu)[0]
                    u = X+lam*Z
                    m_mf, s_mf, tau = mf64(p, fam, u, lam)
                    m_ga, s_ga = gauss64(p, u, lam)
                    occ, _, _, _ = pixel_tilt(p, u, torch.tensor(lam**2/tau, dtype=u.dtype, device=DEV))
                    n_eff = float(((occ > 1e-3) & (occ < 1-1e-3)).sum()+occ[occ >= 1-1e-3].numel())
                    m_ex, s_ex, mA, mB, ess = is_exact(p, fam, u, lam, tau, n_eff, Ms[D]*(4 if fam.ball and D == 3072 else 1), gen)
                    acc['bayes_m'] += float((m_ex-X).square().sum()); acc['mf_m'] += float((m_mf-m_ex).square().sum())
                    acc['ga_m'] += float((m_ga-m_ex).square().sum()); acc['mc_m'] += float((mA-mB).square().sum())/4
                    if not fam.ball:
                        acc['bayes_s'] += float((s_ex-psi).square().sum()); acc['mf_s'] += float((s_mf-s_ex).square().sum())
                        acc['ga_s'] += float((s_ga-s_ex).square().sum())
                    if fam.beta == 2 and k < 16:
                        mg, sg = gsm_exact(p, fam, u, lam)
                        acc['gsm_m'] += float((mg-m_ex).square().sum()); acc['gsm_s'] += float((sg-s_ex).square().sum())
                    acc['ess'].append(ess); acc['tau'].append(tau); acc['n'] += 1
                    if D == 3072:
                        sb = sub['real' if k % 2 == 0 else 'prior']
                        sb['bayes_m'] += float((m_ex-X).square().sum()); sb['mf_m'] += float((m_mf-m_ex).square().sum())
                        sb['ga_m'] += float((m_ga-m_ex).square().sum())
                        if not fam.ball:
                            sb['bayes_s'] += float((s_ex-psi).square().sum())
                            sb['mf_s'] += float((s_mf-s_ex).square().sum()); sb['ga_s'] += float((s_ga-s_ex).square().sum())
                r = dict(cell=fam.name, D=D, lam=lam, trials=acc['n'], M=Ms[D],
                         eps_m_meanfield=acc['mf_m']/acc['bayes_m'], eps_m_gauss=acc['ga_m']/acc['bayes_m'],
                         mc_floor_m=acc['mc_m']/acc['bayes_m'],
                         ess_median=float(np.median(acc['ess'])), ess_min=float(np.min(acc['ess'])),
                         tau_median=float(np.median(acc['tau'])))
                if not fam.ball:
                    r.update(eps_s_meanfield=acc['mf_s']/acc['bayes_s'], eps_s_gauss=acc['ga_s']/acc['bayes_s'])
                if D == 3072:
                    for tag, sb in sub.items():
                        r[tag] = dict(eps_m_meanfield=sb['mf_m']/sb['bayes_m'], eps_m_gauss=sb['ga_m']/sb['bayes_m'])
                        if not fam.ball:
                            r[tag].update(eps_s_meanfield=sb['mf_s']/sb['bayes_s'], eps_s_gauss=sb['ga_s']/sb['bayes_s'])
                if fam.beta == 2:
                    r.update(is_vs_gsm_exact_m=acc['gsm_m']/acc['bayes_m'], is_vs_gsm_exact_s=acc['gsm_s']/acc['bayes_s'])
                rows.append(r)
                print(json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
                (C.HERE/out_name).write_text(json.dumps(rows, indent=1))
    print('total s', time.time()-t_all)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('what'); ap.add_argument('--quick', action='store_true')
    ap.add_argument('--mode', default='scan')
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    data = C.datasets(DEV)
    if a.what == 'g0':
        g0(data)
    else:
        g2(data, a.quick, a.mode)


if __name__ == '__main__':
    main()
