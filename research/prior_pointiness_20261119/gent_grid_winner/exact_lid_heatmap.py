"""MAE of the IDEAL (exact) LID estimator under the protocol readout, for every generalized-t source (beta, nu) and task.

Exact Response only: T_exact(x, lam) = trace of the Jacobian of E[X | X + lam Z = x] under the source's own kernel
(trace_exact/<task>.npz, 24 sources x the first 256 test points x the 29 protocol lambdas; curves.py, quad2.py, mc.py).
No exact Full exists for non-Gaussian sources, and the ball (beta = inf) has no exact reference (its kernel has no score).

Per (task, source): MAE_exact(lam) = mean over the 256 points of |T_exact(x, lam) - d| (d = true LID of the task).
Uniform (Monte Carlo) has a few (point, lam) cells without an estimator at lam 1.27-7.5 (T = NaN): they are left out of
the mean, as in trace_exact/trace_quality.py (nanmean over points).
Two lambda candidate rules: 'all' = the 29 protocol lambdas (0.0039-999), 'lam1' = the 13 lambdas <= 1 (0.0039-0.81).
  (a) oracle : min over the candidates of MAE_exact(lam) on all 256 points.
  (b) split  : select lam on points 0-127 (argmin of their MAE), evaluate on points 128-255, and vice versa; the value is
               the mean of the two evaluations.  Ties -> smallest lambda within 1e-12 (the protocol rule).
Exact-side error: bound = mean over the evaluated points of the error estimate of T_exact (Monte Carlo SE or quadrature
|T(n) - T(n/2)|) at the selected lambda; |MAE(T_hat) - MAE(T)| <= mean |T_hat - T|, so a cell is marked * when the
bound exceeds 5% of its value (as in trace_quality.py).

Trained vs exact (lam1 rule): for every trained model (results_table_lam1.json, beta != inf), trained Response MAE on the
same 256 points at the model's own selected lambda (selected on its 1000 held-out source-train points, lam <= 1):
mean |common_response[:256, k] - d| from runs/<rel>/test_scale_curves.npz; mean over seeds; ratio = that / exact split
MAE (lam1).  Also stored: the exact MAE at the model's own lambda (same 256 points), to separate "chose another lambda"
from "the model's curve differs from the exact one".

Gate: Gaussian source (b2_ninf) MAE_exact(lam) vs independent Gaussian references: seed_pilot/exact_reference.npz rows
0..255 for uniform (closed form), exp, gaussian4, sphere4; spiral_gaussian_only.npz (same quadrature on a Gaussian-only
node set) for spiral; crescent_gauss_ref.npz (semi-analytic) for crescent; spaghetti has no independent corrected
reference (the pilot is known to be wrong near lam 1-2; reported for information).

  /home/coder/project/lid-repo/.venv/bin/python -B exact_lid_heatmap.py
-> exact_lid_table.json, heatmap_exact_response_mae_{split,oracle}{,_lam1}.png, heatmap_trained_over_exact_response_lam1.png
"""
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import FuncFormatter
import numpy as np

HERE = Path(__file__).resolve().parent
EX = HERE/'trace_exact'
PILOT = HERE.parent/'seed_pilot'/'exact_reference.npz'
TASKS = [('spiral', 'spiral (d=1)'), ('uniform', 'uniform (d=20)'), ('exp', 'exp (d=2)'), ('crescent', 'crescent (d=3)'),
         ('gaussian4', 'gaussian4 (d=5)'), ('spaghetti', 'spaghetti (d=1)'), ('sphere4', 'sphere4 (d=5)')]
TASK_OF = {'e1_spiral_pca': 'spiral', 'e2_uniform_pca': 'uniform', 'e6_exp_pca': 'exp', 'e7_crescent_moon_radius3.0': 'crescent',
           'e8_gaussian4_pca': 'gaussian4', 'e8_spaghetti_pca': 'spaghetti', 'e8_sphere4_pca': 'sphere4'}
PILOT_NAME = dict(spiral='spiral', uniform='uniform', exp='exp', crescent='crescent', gaussian4='gaussian4',
                  spaghetti='spaghetti', sphere4='sphere4')
D_TASK = dict(spiral=1, uniform=20, exp=2, crescent=3, gaussian4=5, spaghetti=1, sphere4=5)
METHOD = dict(spiral='1-D quadrature', spaghetti='1-D quadrature', sphere4='1-D quadrature', gaussian4='2-D quadrature',
              exp='2-D quadrature', crescent='Monte Carlo', uniform='Monte Carlo')
BETAS = ['2', '3', '4', '8']
NUS = ['2.5', '3', '5', '10', '30', 'inf']
ROWS = BETAS+['inf']          # last row = ball: no exact reference, drawn as '—'
N_PTS, N_LAM1, TIE = 256, 13, 1e-12
HALF_A, HALF_B = np.arange(0, 128), np.arange(128, 256)
RULES = ('all', 'lam1')


def fmt_lam(l):
    return f'{l:.2g}' if l < 100 else f'{l:.0f}'


def mae_curve(T, d, idx):
    """MAE over the points idx at every lambda, NaN cells left out; also the number of valid points per lambda."""
    A = np.abs(T[idx]-d)
    return np.nanmean(A, 0), np.isfinite(A).sum(0)


def select(curve, cand):
    best = curve[cand].min()
    return int(cand[np.flatnonzero(curve[cand] <= best+TIE)[0]])


def err_mean(err, T, idx, k):
    e = err[idx, k]
    return float(np.mean(e[np.isfinite(T[idx, k])]))


def readouts(T, err, lam, d):
    curve, nval = mae_curve(T, d, np.arange(N_PTS))
    cA, _ = mae_curve(T, d, HALF_A)
    cB, _ = mae_curve(T, d, HALF_B)
    out = dict(mae_per_lam=curve.tolist(), n_valid_points_per_lam=nval.tolist())
    for rule in RULES:
        cand = np.arange(len(lam)) if rule == 'all' else np.arange(N_LAM1)
        k = select(curve, cand)
        out[f'oracle_{rule}'] = dict(mae=float(curve[k]), index=k, lam=float(lam[k]),
                                     exact_err_bound=err_mean(err, T, np.arange(N_PTS), k), n_valid=int(nval[k]))
        kA, kB = select(cA, cand), select(cB, cand)
        evB, evA = float(cB[kA]), float(cA[kB])          # selected on A, evaluated on B; and vice versa
        out[f'split_{rule}'] = dict(mae=0.5*(evB+evA), sel_on_A=dict(index=kA, lam=float(lam[kA]), mae_on_B=evB),
                                    sel_on_B=dict(index=kB, lam=float(lam[kB]), mae_on_A=evA),
                                    exact_err_bound=0.5*(err_mean(err, T, HALF_B, kA)+err_mean(err, T, HALF_A, kB)))
    return out


def load_exact():
    ex = {}
    for short, _ in TASKS:
        z = np.load(EX/f'{short}.npz')
        ex[short] = dict(T=z['T'], err=z['err'], sources=[str(s) for s in z['sources']], lam=z['lam'], kind=str(z['err_kind']))
    lam = ex['spiral']['lam']
    for short in ex:
        assert np.allclose(ex[short]['lam'], lam, rtol=1e-12)
        assert ex[short]['T'].shape == (24, N_PTS, len(lam))
    return ex, lam


def gaussian_gate(ex, lam):
    """MAE_exact(lam) of b2_ninf vs an independent Gaussian reference, and the Gaussian-cell readouts with that reference."""
    pilot = np.load(PILOT)
    out = {}
    for short, _ in TASKS:
        d = D_TASK[short]
        e = ex[short]; g = e['sources'].index('b2_ninf')
        T = e['T'][g]
        refs = {}
        if short in ('uniform', 'exp', 'gaussian4', 'sphere4', 'spaghetti', 'spiral', 'crescent'):
            p = pilot[f'{PILOT_NAME[short]}__Tref'][:N_PTS]
            assert np.allclose(pilot[f'{PILOT_NAME[short]}__lam'], lam, rtol=1e-12)
            refs['seed_pilot_exact_reference_rows_0_255'] = p
        if short == 'spiral':
            refs['spiral_gaussian_only'] = np.load(EX/'spiral_gaussian_only.npz')['T'][0]
        if short == 'crescent':
            refs['crescent_gauss_ref_semi_analytic'] = np.load(EX/'crescent_gauss_ref.npz')['T']
        primary = dict(spiral='spiral_gaussian_only', crescent='crescent_gauss_ref_semi_analytic',
                       spaghetti=None).get(short, 'seed_pilot_exact_reference_rows_0_255')
        mine, _ = mae_curve(T, d, np.arange(N_PTS))
        rec = dict(primary_reference=primary, exact_err_kind=e['kind'],
                   mean_exact_err_estimate=float(np.mean(e['err'][g][np.isfinite(T)])), references={})
        for name, R in refs.items():
            theirs, _ = mae_curve(R, d, np.arange(N_PTS))
            valid = np.isfinite(T)
            r_out = readouts(R, np.zeros_like(R), lam, d)
            rec['references'][name] = dict(
                max_abs_diff_mae_curve=float(np.max(np.abs(mine-theirs))),
                max_abs_diff_mae_curve_lam1=float(np.max(np.abs(mine-theirs)[:N_LAM1])),
                max_abs_diff_pointwise=float(np.max(np.abs(T-R)[valid])),
                mean_abs_diff_pointwise=float(np.mean(np.abs(T-R)[valid])),
                readouts_with_reference={k: r_out[k]['mae'] for k in ('oracle_all', 'oracle_lam1', 'split_all', 'split_lam1')},
                selected_with_reference={k: (r_out[k]['index'] if k.startswith('oracle') else
                                             [r_out[k]['sel_on_A']['index'], r_out[k]['sel_on_B']['index']])
                                         for k in ('oracle_all', 'oracle_lam1', 'split_all', 'split_lam1')})
        out[short] = rec
    return out


def trained_rows(ex, lam):
    rows = json.loads((HERE/'results_table_lam1.json').read_text())
    out = []
    for r in rows:
        if r['beta'] == 'inf':
            continue
        short = TASK_OF[r['task']]; d = D_TASK[short]
        run = HERE/'runs'/r['rel']
        s = np.load(run/'test_scale_curves.npz'); p = np.load(run/'test_predictions.npz')
        assert np.allclose(s['common_scales'], lam, rtol=1e-12), r['rel']
        assert np.array_equal(p['query_ids'][:N_PTS], np.arange(N_PTS)), r['rel']
        assert np.all(p['target'] == d), (r['rel'], np.unique(p['target']))
        k = r['selected_index']
        assert k < N_LAM1 and abs(lam[k]-r['selected_lambda']) < 1e-9*lam[k]
        resp = s['common_response'].astype(np.float64)
        chk = float(np.abs(resp[:, k]-p['target']).mean())
        assert abs(chk-r['response_mae']) < 1e-6, (r['rel'], chk, r['response_mae'])
        src = f"b{r['beta']}_n{r['nu']}"
        e = ex[short]; si = e['sources'].index(src)
        Te = e['T'][si]
        out.append(dict(rel=r['rel'], task=short, beta=r['beta'], nu=r['nu'], seed=r['seed'], selected_index=k,
                        selected_lambda=float(lam[k]), trained_response_mae_256=float(np.abs(resp[:N_PTS, k]-d).mean()),
                        trained_response_mae_1000=chk,
                        exact_mae_at_model_lambda=float(np.nanmean(np.abs(Te[:, k]-d)))))
    return out


def panel(ax, M, sub1, sub2, star, title, log=False):
    finite = np.isfinite(M)
    norm = LogNorm(vmin=np.nanmin(M[finite]), vmax=np.nanmax(M[finite])) if log else None
    im = ax.imshow(np.ma.masked_invalid(M), cmap='viridis_r', aspect='auto', norm=norm)
    lo, hi = np.nanmin(M), np.nanmax(M)
    for i in range(M.shape[0]):
        for k in range(M.shape[1]):
            if not np.isfinite(M[i, k]):
                ax.text(k, i, '—', ha='center', va='center', fontsize=9, color='0.4'); continue
            f = (np.log(M[i, k])-np.log(lo))/(np.log(hi)-np.log(lo)+1e-12) if log else (M[i, k]-lo)/(hi-lo+1e-12)
            c = 'white' if f > 0.55 else 'black'
            v = M[i, k]
            txt = f'{v:.3f}' if v >= 0.001 or v == 0 else f'{v:.1e}'
            if log and v >= 10:
                txt = f'{v:.1f}' if v < 100 else (f'{v:.0f}' if v < 1e4 else f'{v:.1e}')
            ax.text(k, i-0.16, txt+('*' if star is not None and star[i][k] else ''), ha='center', va='center', fontsize=8.5, color=c)
            if sub1[i][k]:
                ax.text(k, i+0.12, sub1[i][k], ha='center', va='center', fontsize=5.6, color=c)
            if sub2 is not None and sub2[i][k]:
                ax.text(k, i+0.33, sub2[i][k], ha='center', va='center', fontsize=5.6, color=c)
    ax.set_title(title, fontsize=9.5)
    cb = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    if log:
        fm = FuncFormatter(lambda v, _: f'{v:g}')
        cb.ax.yaxis.set_major_formatter(fm)
        cb.ax.yaxis.set_minor_formatter(fm if hi/lo < 10 else FuncFormatter(lambda v, _: ''))   # minor labels only within a decade
        cb.ax.tick_params(which='both', labelsize=7)


def ticks(ax):
    ax.set_xticks(range(len(NUS)), [f'ν={n}' if n != 'inf' else 'ν=∞' for n in NUS], fontsize=8)
    ax.set_yticks(range(len(ROWS)), [f'β={b}' if b != 'inf' else 'ball' for b in ROWS], fontsize=8)


def geomean_panel(logr):
    """logr[(beta, nu)] = [(task, log ratio)] -> geometric mean over all tasks, and sub-text with the mean without spaghetti."""
    R = np.full((len(ROWS), len(NUS)), np.nan)
    sub = [['']*len(NUS) for _ in ROWS]
    for i, b in enumerate(BETAS):
        for k, n in enumerate(NUS):
            if logr[(b, n)]:
                R[i, k] = np.exp(np.mean([v for _, v in logr[(b, n)]]))
                r6 = np.exp(np.mean([v for s_, v in logr[(b, n)] if s_ != 'spaghetti']))
                sub[i][k] = f'6 tasks: {r6:.3g}'
    return R, sub


def draw_exact(cells, key, out, what):
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    logr = defaultdict(list)
    for ax, (short, name) in zip(axes.flat, TASKS):
        M = np.full((len(ROWS), len(NUS)), np.nan)
        sub = [['']*len(NUS) for _ in ROWS]; star = [[False]*len(NUS) for _ in ROWS]
        g = cells[short]['b2_ninf'][key]['mae']
        for i, b in enumerate(BETAS):
            for k, n in enumerate(NUS):
                c = cells[short][f'b{b}_n{n}'][key]
                M[i, k] = c['mae']
                star[i][k] = c['exact_err_bound'] > 0.05*c['mae']
                if key.startswith('split'):
                    la, lb = c['sel_on_A']['lam'], c['sel_on_B']['lam']
                    sub[i][k] = f'λ {fmt_lam(la)}' if c['sel_on_A']['index'] == c['sel_on_B']['index'] else \
                        f'λ {fmt_lam(la)} | {fmt_lam(lb)}'
                else:
                    sub[i][k] = f'λ {fmt_lam(c["lam"])}'
                logr[(b, n)].append((short, np.log(c['mae']/g)))
        panel(ax, M, sub, None, star, f'{name} — exact: {METHOD[short]}')
        ticks(ax)
    R, sub6 = geomean_panel(logr)
    ax = axes.flat[-1]
    panel(ax, R, sub6, None, None, 'MAE / MAE(Gaussian cell β=2, ν=∞), geom. mean over 7 tasks\n(small: 6 tasks, without spaghetti, '
          'whose exact MAE is ≤ 4e-6)')
    ticks(ax)
    fig.suptitle(f'IDEAL estimator: EXACT Response (trace of the Jacobian of E[X|Y] under each source\'s own kernel; no exact Full '
                 f'for non-Gaussian sources), MAE vs true d on the first 256 test points\n{what}.\nSmall text: selected λ'
                 + (' (selected on points 0-127 | on 128-255, one value if equal)' if key.startswith('split') else '') +
                 '. * = exact-side error bound > 5% of the value. '
                 'Ball: no exact reference. Lower = lighter.', fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(out)


def draw_ratio(cells, trained, out):
    by = defaultdict(list)
    for t in trained:
        by[(t['task'], t['beta'], t['nu'])].append(t)
    fig, axes = plt.subplots(2, 4, figsize=(23, 10.5))
    logr = defaultdict(list)
    summary = {}
    for ax, (short, name) in zip(axes.flat, TASKS):
        M = np.full((len(ROWS), len(NUS)), np.nan)
        s1 = [['']*len(NUS) for _ in ROWS]; s2 = [['']*len(NUS) for _ in ROWS]
        for i, b in enumerate(BETAS):
            for k, n in enumerate(NUS):
                ts = by.get((short, b, n), [])
                if not ts:
                    continue
                tr = float(np.mean([t['trained_response_mae_256'] for t in ts]))
                exs = cells[short][f'b{b}_n{n}']['split_lam1']['mae']
                M[i, k] = tr/exs
                logr[(b, n)].append((short, np.log(M[i, k])))
                lams = sorted({t['selected_lambda'] for t in ts})
                s1[i][k] = f'{tr:.3f} / ' + (f'{exs:.3f}' if exs >= 0.001 else f'{exs:.0e}') + (f'  n={len(ts)}' if len(ts) < 3 else '')
                s2[i][k] = 'λm ' + (fmt_lam(lams[0]) if len(lams) == 1 else f'{fmt_lam(lams[0])}–{fmt_lam(lams[-1])}')
                summary[f'{short}/b{b}_n{n}'] = dict(trained_mae_mean=tr, exact_split_lam1=exs, ratio=M[i, k], n_seeds=len(ts),
                                                    trained_lambdas=[t['selected_lambda'] for t in ts],
                                                    exact_mae_at_model_lambda_mean=float(np.mean([t['exact_mae_at_model_lambda'] for t in ts])))
        panel(ax, M, s1, s2, None, f'{name}', log=True)
        ticks(ax)
    R, sub6 = geomean_panel(logr)
    ax = axes.flat[-1]
    panel(ax, R, sub6, None, None, 'trained / exact, geom. mean over 7 tasks\n(small: 6 tasks, without spaghetti, '
          'whose exact MAE is ≤ 4e-6)', log=True)
    ticks(ax)
    fig.suptitle('Trained-model Response MAE / IDEAL (exact Response) MAE, both with λ ≤ 1 (13 scales ≤ 0.81), same 256 test points\n'
                 'trained: mean over 3 seeds at each model\'s own selected λ (selected on its 1000 held-out points); exact: split readout.\n'
                 'Small text: trained MAE / exact MAE; λm = trained selected λ (range over seeds). Log colour scale; < 1 would mean trained '
                 'beats exact (error cancellation). Lower = lighter.', fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(out)
    gm6 = {f'b{b}_n{n}': float(np.exp(np.mean([v for s_, v in logr[(b, n)] if s_ != 'spaghetti']))) for b in BETAS for n in NUS}
    return summary, {f'b{b}_n{n}': float(R[i, k]) for i, b in enumerate(BETAS) for k, n in enumerate(NUS) if np.isfinite(R[i, k])}, gm6


def main():
    ex, lam = load_exact()
    cells = {}
    for short, _ in TASKS:
        e = ex[short]; d = D_TASK[short]
        cells[short] = {src: readouts(e['T'][si], e['err'][si], lam, d) for si, src in enumerate(e['sources'])}
    gate = gaussian_gate(ex, lam)
    trained = trained_rows(ex, lam)
    draw_exact(cells, 'split_all', HERE/'heatmap_exact_response_mae_split.png',
               'Split readout: λ selected on one half of the points, MAE on the other half, mean of both directions; λ among all 29 scales 0.0039-999')
    draw_exact(cells, 'split_lam1', HERE/'heatmap_exact_response_mae_split_lam1.png',
               'Split readout: λ selected on one half of the points, MAE on the other half, mean of both directions; λ among the 13 scales ≤ 0.81')
    draw_exact(cells, 'oracle_all', HERE/'heatmap_exact_response_mae_oracle.png',
               'Oracle readout: min over λ of the MAE on all 256 points; λ among all 29 scales 0.0039-999')
    draw_exact(cells, 'oracle_lam1', HERE/'heatmap_exact_response_mae_oracle_lam1.png',
               'Oracle readout: min over λ of the MAE on all 256 points; λ among the 13 scales ≤ 0.81')
    summary, ratio_gm, ratio_gm6 = draw_ratio(cells, trained, HERE/'heatmap_trained_over_exact_response_lam1.png')
    ratio_to_gauss, ratio_to_gauss6 = {}, {}
    for key in ('oracle_all', 'oracle_lam1', 'split_all', 'split_lam1'):
        lr = lambda s, b, n: np.log(cells[s][f'b{b}_n{n}'][key]['mae']/cells[s]['b2_ninf'][key]['mae'])
        ratio_to_gauss[key] = {f'b{b}_n{n}': float(np.exp(np.mean([lr(s, b, n) for s, _ in TASKS]))) for b in BETAS for n in NUS}
        ratio_to_gauss6[key] = {f'b{b}_n{n}': float(np.exp(np.mean([lr(s, b, n) for s, _ in TASKS if s != 'spaghetti'])))
                                for b in BETAS for n in NUS}
    # where the minimum sits at the smallest lambda, the exact MAE should be set by the on-manifold width of the kernel:
    # fit log MAE(split_all) = a + p log rms over the 24 sources, rms = per-coordinate RMS of the restricted kernel in the
    # data-subspace dimension (trace_exact/exact_curves.json, restricted_rms)
    rms = json.loads((EX/'exact_curves.json').read_text())['restricted_rms']
    rms_fit = {}
    for short, _ in TASKS:
        x = np.log([rms[f'b{b}_n{n}'][short] for b in BETAS for n in NUS])
        y = np.log([cells[short][f'b{b}_n{n}']['split_all']['mae'] for b in BETAS for n in NUS])
        slope, icpt = np.polyfit(x, y, 1)
        rms_fit[short] = dict(slope_p=float(slope), r2=float(np.corrcoef(x, y)[0, 1]**2))
    table = dict(description=__doc__.split('\n\n')[0]+' '+__doc__.split('\n\n')[1], lam=lam.tolist(), n_lam1=N_LAM1, d=D_TASK,
                 exact_method=METHOD, exact_err_kind={s: ex[s]['kind'] for s in ex},
                 note_ball='beta = inf (ball): no exact reference (kernel has no score); shown as —',
                 note_uniform_nan=f"uniform: {int(np.isnan(ex['uniform']['T']).sum())} (source, point, lam) cells without a Monte "
                                  'Carlo estimator, all at lam 1.27-7.5; left out of the point mean (nanmean, as trace_quality.py)',
                 cells=cells, ratio_to_gaussian_geomean=ratio_to_gauss, ratio_to_gaussian_geomean_without_spaghetti=ratio_to_gauss6,
                 gaussian_gate=gate, log_mae_split_all_vs_log_restricted_rms=rms_fit,
                 trained_vs_exact_lam1=dict(cells=summary, geomean_over_tasks=ratio_gm, geomean_without_spaghetti=ratio_gm6,
                                            models=trained))
    (HERE/'exact_lid_table.json').write_text(json.dumps(table, indent=1))
    print(HERE/'exact_lid_table.json', len(trained), 'trained models')


if __name__ == '__main__':
    main()
