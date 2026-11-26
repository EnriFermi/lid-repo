"""Normalised held-out FM loss of every model with model outputs (run_models.py) and exact posteriors (run_exact.py)
-> ../loss_normalized_table.json.

Random variables (all in normalised units, one draw): X ~ uniform on the first 256 of the cell's 1000 held-out source-train
points; t = 0.001 + 0.999 U, U ~ Uniform(0, 1); Z ~ the model's own noise source (full 30-D kernel, unit coordinate
variance); Y = t X + (1 - t) Z.  16 draws (t, Z) per point = the first 16 of the 64 draws of heldout_loss.py (same CUDA
generators and seeds, make_draws.py), so 4096 draws per model.  Expectations E[.] below are means over these draws.
Per draw and head (velocity: target T = X - Z, exact e = v*(Y, t) = E[X - Z | Y]; score: T = psi(Z), e = s*(Y, t) = E[psi(Z) | Y];
m = model output; |.|^2 summed over the 30 coordinates, divided by 30):
  L     = |m - T|^2/30                       model loss (on this subset)
  exc   = |m - e|^2/30                       model excess, computed directly per draw
  Lstar = E[|T - e|^2 | Y]/30                Bayes floor, Rao-Blackwellised (closed-form conditional expectation given Y)
  LstarD= |T - e|^2/30                       Bayes floor, direct per draw (same expectation; used in the gate)
  cross = (T - e).(e - m)/30                 so that L = LstarD + exc + 2 cross exactly; E[cross] = 0 iff e is the exact
                                             conditional mean (this is the posterior-code gate)
  For the Monte Carlo tasks (crescent, uniform) e carries estimation noise delta with known variance V: exc, LstarD and
  cross are de-biased (exc - V, LstarD - V, cross + V; their sum is unchanged).
  L0    loss of the best constant predictor ON THE SAME DRAWS: E|T - E[T]|^2/30 (velocity: = tr Cov_emp(X)/30 + mean |Z|^2/30
        - small cross terms; score: mean |psi(Z) - mean psi|^2/30).  Population values (velocity: tr Cov over the 1000
        held-out points / 30 + 1; score: E_{Z ~ source}|psi(Z)|^2/30 in closed form) are stored as L0_pop.
  unlearned fraction U = E[exc] / (L0 - E[LstarD])   (= (L - L*) / (L0 - L*) up to 2 E[cross], which is 0 in expectation).
  L*, L0 and L are all expectations over the same empirical law (X uniform on the 256 points, the 16 draws of (t, Z) each),
  as specified; the Rao-Blackwellised Lstar replaces X by the POPULATION posterior and differs from LstarD by the sampling
  of the 256 points (large for the spiral, whose |X|^2 is heavy-tailed: the rare outer-turn points carry most of tr Cov X).
Bins of the draw's noise scale lam = (1 - t)/t (nominal) and of lam * s_d (matched; s_d^2 = c^2 M(d+1)/(d M(d-1)),
d = the task's intrinsic dimension, common.s2_matched): U_bin = E[exc 1_bin] / E[(|T - E T|^2/30 - LstarD) 1_bin].
Standard errors: delta method over the 256 points (the 16 draws of a point are one cluster).
"""
import json
import math

import numpy as np
from scipy.special import betaln, gammaln

import common as C

BINS = [0.0, 0.1, 1.0, np.inf]
BIN_NAMES = ['< 0.1', '0.1 - 1', '> 1']
DATA = C.CODE.parent.parent/'data/lid_benchmarks_exact/benchmarks'


def L0_score(src):
    """E|psi(Z)|^2 / 30, closed form (R^beta / nu ~ BetaPrime(D/beta, nu/beta); nu = inf: R^beta / beta ~ Gamma(D/beta))."""
    b, n, D, s2 = src.beta, src.nu, C.D, src.s**2
    if src.gaussian:
        return 1.0
    if src.finite:
        e = (n+D)**2*n**(-2/b)/s2*math.exp(betaln((D-2)/b+2, (n+2)/b)-betaln(D/b, n/b))
    else:
        e = b**(2-2/b)*math.exp(gammaln((D-2)/b+2)-gammaln(D/b))/s2
    return e/D


def ratio_se(num, den):
    """num, den (P,) per-point means; returns ratio of means and its delta-method SE."""
    R = num.mean()/den.mean()
    inf = (num-R*den)/den.mean()
    return float(R), float(inf.std(ddof=1)/math.sqrt(len(num)))


def mean_se(a):
    return float(a.mean()), float(a.std(ddof=1)/math.sqrt(len(a)))


def head_stats(m, T, ex, floor_rb, V, L0_pop, lam_nom, lam_matched):
    """m, T, e (P, J, 30); floor_rb, V (P, J) sums over coordinates.  Returns dict."""
    e = ex
    L0d = ((T-T.reshape(-1, 30).mean(0))**2).sum(-1)/30              # per-draw trivial loss (best constant on these draws)
    L0 = float(L0d.mean())
    L = ((m-T)**2).sum(-1)/30
    exc = (((m-e)**2).sum(-1)-V)/30
    exc_raw = ((m-e)**2).sum(-1)/30
    LsD = (((T-e)**2).sum(-1)-V)/30
    cross = (((T-e)*(e-m)).sum(-1)+V)/30
    Ls = floor_rb/30
    out = {}
    for k, a in (('L', L), ('exc', exc), ('exc_raw', exc_raw), ('Lstar', Ls), ('LstarD', LsD), ('cross', cross)):
        out[k], out[k+'_se'] = mean_se(a.mean(1))
    out['identity_maxabs'] = float(np.abs(L-(LsD+exc+2*cross)).max())
    out['L0'], out['L0_pop'] = L0, L0_pop
    out['U'], out['U_se'] = ratio_se(exc.mean(1), (L0d-LsD).mean(1))
    out['U_rb_pop'] = float(exc.mean()/(L0_pop-Ls.mean()))           # population variant (Rao-Blackwellised floor, L0_pop)
    out['exc_over_LstarD'] = float(exc.mean()/LsD.mean())
    d = (LsD-Ls).mean(1)
    out['LstarD_minus_Lstar'], out['LstarD_minus_Lstar_se'] = mean_se(d)
    for name, lamv in (('nominal', lam_nom), ('matched', lam_matched)):
        rows = []
        for lo, hi, bn in zip(BINS[:-1], BINS[1:], BIN_NAMES):
            ind = (lamv >= lo) & (lamv < hi)
            nb = int(ind.sum())
            if nb < 50:
                rows.append(dict(bin=bn, n=nb, U=None, U_se=None)); continue
            num = (exc*ind).sum(1)/ind.shape[1]; den = ((L0d-LsD)*ind).sum(1)/ind.shape[1]
            U, se = ratio_se(num, den)
            rows.append(dict(bin=bn, n=nb, U=U, U_se=se, exc=float((exc*ind).sum()/nb), LstarD=float((LsD*ind).sum()/nb),
                             Lstar_rb=float((Ls*ind).sum()/nb), L0=float((L0d*ind).sum()/nb)))
        out['bins_'+name] = rows
    return out


def main():
    old_rows = {}
    out_path = C.GRID/'loss_normalized_table.json'
    heldout = {r['rel']: r for r in json.loads((C.GRID/'loss_table.json').read_text())}
    rows = []
    cache = {}
    for task_dir in C.TASKS:
        task = C.SHORT[task_dir]
        dr = C.load_draws(task)
        srcs = list(dr['sources'])
        x = dr['x'].astype(np.float64)                                  # (P, 30)
        tt = dr['t'].astype(np.float64)
        lam_nom = (1-tt)/tt
        run0 = C.GRID/'runs/b2_ninf/seed0'/task_dir
        ids = np.load(run0/'holdout_curve.npz')['query_ids']
        raw = np.load(DATA/str(dr['dataset'])/'train'/'coefficients.npy')[ids].astype(np.float32)
        x1000 = ((raw-dr['mean'].astype(np.float32).reshape(1, -1))/np.float32(dr['scale'])).astype(np.float64)
        L0v = float(np.trace(np.cov(x1000.T, bias=True)))/30+1.0
        for src_tag in srcs:
            ef = C.HERE/'exact'/task/f'{src_tag}.npz'
            if not ef.exists():
                continue
            src = C.Src(src_tag); si = srcs.index(src_tag)
            E = np.load(ef)
            P, J = tt.shape
            z = dr['z'][si].astype(np.float64)
            Tv = x[:, None, :]-z
            Ts = C.score_target(src, z) if src.has_score else None
            lam_m = lam_nom*math.sqrt(C.s2_matched(src, C.D_TASK[task]))
            ev = E['vstar'].reshape(P, J, 30); fv = E['floor_v'].reshape(P, J)
            Vv = E['var_v'].reshape(P, J)
            if src.has_score:
                es = E['sstar'].reshape(P, J, 30); fs = E['floor_s'].reshape(P, J); Vs = E['var_s'].reshape(P, J)
            quad_rel_v = float((E['err_v']/np.maximum(E['floor_v'], 1e-300)).max())
            quad_rel_s = float((E['err_s']/np.maximum(E['floor_s'], 1e-300)).max()) if src.has_score else None
            for seed in (0, 1, 2):
                mf = C.HERE/'model_out'/src_tag/f'seed{seed}'/f'{task}.npz'
                if not mf.exists():
                    continue
                rel = f'{src_tag}/seed{seed}/{task_dir}'
                M = np.load(mf)
                row = dict(rel=rel, beta=src_tag[1:].split('_n')[0], nu=src_tag.split('_n')[1], seed=seed, task=task,
                           d_task=C.D_TASK[task], s_d=math.sqrt(C.s2_matched(src, C.D_TASK[task])), n_points=P, draws_per_point=J,
                           exact_method={'crescent': 'mc', 'uniform': 'mc'}.get(task, 'quadrature'),
                           exact_quad_max_err_over_floor_v=quad_rel_v, exact_quad_max_err_over_floor_s=quad_rel_s,
                           exact_mc_max_var_over_floor_v=float((E['var_v']/E['floor_v']).max()),
                           exact_mc_min_ess=float(np.nanmin(E['ess'])) if np.isfinite(E['ess']).any() else None)
                mv = M['velocity'].astype(np.float64).reshape(P, J, 30)
                row['velocity'] = head_stats(mv, Tv, ev, fv, Vv, L0v, lam_nom, lam_m)
                if src.has_score:
                    ms = M['score'].astype(np.float64).reshape(P, J, 30)
                    row['score'] = head_stats(ms, Ts, es, fs, Vs, L0_score(src), lam_nom, lam_m)
                h = heldout.get(rel)
                if h is not None:
                    row['heldout_loss_velocity'], row['heldout_loss_velocity_se'] = h['velocity'], h['velocity_se']
                    row['heldout_loss_score'], row['heldout_loss_score_se'] = h['score'], h['score_se']
                rows.append(row)
            if src.has_score:
                cache[(task, src_tag)] = float((((C.score_target(src, z))**2).sum(-1)).mean()/30)
    gates = make_gates(rows, cache)
    table = dict(description=__doc__, sizes=dict(points=256, draws_per_point=16, draws_per_model=4096,
                                                 subset='first 16 of the 64 draws of heldout_loss.py for the first 256 of the 1000 held-out points'),
                 bins=dict(edges=BINS[1:-1], names=BIN_NAMES), gates=gates, models=rows)
    out_path.write_text(json.dumps(table, indent=1, default=float))
    print(len(rows), 'models ->', out_path)
    print(json.dumps(gates, indent=1, default=float)[:6000])


def make_gates(rows, mc_psi2):
    g = {}
    for head in ('velocity', 'score'):
        R = [r for r in rows if head in r]
        if not R:
            continue
        H = [r[head] for r in R]
        zc = np.array([h['cross']/max(h['cross_se'], 1e-300) for h in H])
        zd = np.array([h['LstarD_minus_Lstar']/max(h['LstarD_minus_Lstar_se'], 1e-300) for h in H])
        g[head] = dict(
            n_models=len(R), U_se_max=float(max(h['U_se'] for h in H)), U_se_median=float(np.median([h['U_se'] for h in H])),
            L0_emp_over_pop_range=[float(min(h['L0']/h['L0_pop'] for h in H)), float(max(h['L0']/h['L0_pop'] for h in H))],
            min_exc_raw=float(min(h['exc_raw'] for h in H)),
            n_exc_debiased_below_minus_2se=int(sum(h['exc'] < -2*h['exc_se'] for h in H)),
            n_Lstar_above_L=int(sum(h['Lstar'] > h['L'] for h in H)), n_LstarD_above_L=int(sum(h['LstarD'] > h['L'] for h in H)),
            max_identity_abs=float(max(h['identity_maxabs'] for h in H)),
            cross_z_rms=float(np.sqrt((zc**2).mean())), cross_z_maxabs=float(np.abs(zc).max()),
            cross_frac_abs_z_gt_3=float((np.abs(zc) > 3).mean()),
            worst_cross=sorted([(r['rel'], round(float(z), 2)) for r, z in zip(R, zc)], key=lambda a: -abs(a[1]))[:5],
            floor_direct_vs_rb_z_rms=float(np.sqrt((zd**2).mean())), floor_direct_vs_rb_z_maxabs=float(np.abs(zd).max()),
            max_cross_over_exc=float(max(abs(h['cross'])/max(h['exc'], 1e-12) for h in H)))
        # Gaussian models: excess vs heldout_loss.py L minus my L*
        zz = []
        for r in R:
            if (r['beta'], r['nu']) != ('2', 'inf') or r.get('heldout_loss_'+head) is None:
                continue
            h = r[head]
            dval = (r['heldout_loss_'+head]-h['LstarD'])-h['exc']
            se = math.sqrt(r['heldout_loss_'+head+'_se']**2+h['L_se']**2+h['LstarD_minus_Lstar_se']**2+4*h['cross_se']**2)
            zz.append((r['rel'], dval, se, dval/se, h['exc'], r['heldout_loss_'+head]-h['LstarD']))
        if zz:
            za = np.array([a[3] for a in zz])
            g[head]['gaussian_models_exc_vs_heldoutL_minus_Lstar'] = dict(
                n=len(zz), z_rms=float(np.sqrt((za**2).mean())), z_maxabs=float(np.abs(za).max()),
                rows=[dict(rel=a[0], exc=a[4], heldoutL_minus_Lstar=a[5], diff=a[1], se=a[2]) for a in zz])
        za = []
        for r in R:
            if r.get('heldout_loss_'+head) is None:
                continue
            h = r[head]
            se = math.sqrt(r['heldout_loss_'+head+'_se']**2+h['L_se']**2)
            za.append((r['heldout_loss_'+head]-h['L'])/se)
        za = np.array(za)
        g[head]['subset_L_vs_heldout_L_all_models'] = dict(n=len(za), z_rms=float(np.sqrt((za**2).mean())),
                                                            z_maxabs=float(np.abs(za).max()))
    ratios = []
    for r in rows:
        if 'score' in r:
            key = (r['task'], r['rel'].split('/')[0])
            ratios.append(mc_psi2[key]/r['score']['L0_pop'])
    g['score_L0_closed_form_vs_draw_mean_ratio_range'] = [float(min(ratios)), float(max(ratios))] if ratios else None
    return g


if __name__ == '__main__':
    main()
