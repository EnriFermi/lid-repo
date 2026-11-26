"""Quality of the model Jacobian trace (Response) against the EXACT trace for the model's own noise law.

Inputs: trace_exact/<task>.npz (exact trace T and its error estimate per source, 256 trace points x 29 lambdas; from
curves.py, quad2.py, mc.py) and runs/<b..>_<n..>/seed<s>/<task>/test_scale_curves.npz['common_response'] rows 0..255
(= the trace points; protocol test order) for every complete model (complete.json present).  The ball (beta = inf) is
skipped: its kernel has no score (psi = -grad log k is singular), so the covariance formula for the exact trace does not
apply.

Per model and lambda: MAE_lam = mean over the 256 points of |Response - T_exact|; signed_lam = mean of (Response - T_exact).
Summaries: mae_lam1 = mean of MAE_lam over the 13 lambdas <= 0.81; mae_all = mean over all 29; signed_lam1/signed_all
likewise.  Exact-side uncertainty: bound_lam1/bound_all = mean over points and lambdas of the error estimate of T_exact
(Monte Carlo SE or quadrature |T(n) - T(n/2)|); since |MAE(T_hat) - MAE(T)| <= mean |T_hat - T|, this bounds the effect
of the exact-side error on the plotted value up to the SE-to-error factor; a cell is flagged when bound > 5% of its value.
Gate (3): Gaussian cells, MAE of Response vs the seed_pilot reference (rows 0..255) vs training/<rel>/trace.jsonl
(last row with weights 'ema').

  python -B trace_quality.py      -> trace_quality_table.json, ../heatmap_trace_mae_lam1.png, ../heatmap_trace_mae.png
"""
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import kern

HERE = Path(__file__).resolve().parent
GRID = HERE.parent
TASK_LABEL = {'spiral': 'spiral (d=1)', 'uniform': 'uniform (d=20)', 'exp': 'exp (d=2)', 'crescent': 'crescent (d=3)',
              'gaussian4': 'gaussian4 (d=5)', 'spaghetti': 'spaghetti (d=1)', 'sphere4': 'sphere4 (d=5)'}
METHOD = {'spiral': '1-D quadrature', 'spaghetti': '1-D quadrature', 'sphere4': '1-D quadrature (symmetry)',
          'gaussian4': '2-D quadrature (symmetry)', 'exp': '2-D quadrature', 'crescent': 'Monte Carlo', 'uniform': 'Monte Carlo'}
NUS = kern.NUS
BETAS = kern.BETAS
N_LAM1 = 13


def load_exact():
    ex = {}
    for task in kern.TASKS:
        short = kern.SHORT[task]
        f = HERE/f'{short}.npz'
        if f.exists():
            z = np.load(f)
            ex[task] = dict(T=z['T'], err=z['err'], sources=list(z['sources']), lam=z['lam'], tref=z['Tref_gauss'],
                            kind=str(z['err_kind']))
    return ex


def main():
    ex = load_exact()
    rows, gate3 = [], []
    for c in sorted((GRID/'runs').glob('*/seed*/*/complete.json')):
        rel = c.parent.relative_to(GRID/'runs')
        src, seed, task = str(rel).split('/')
        if src.startswith('binf') or task not in ex:
            continue
        e = ex[task]
        if src not in e['sources']:
            continue
        si = e['sources'].index(src)
        z = np.load(c.parent/'test_scale_curves.npz')
        assert np.allclose(z['common_scales'], e['lam'], rtol=1e-12)
        R = z['common_response'][:kern.N_POINTS]
        T, err = e['T'][si], e['err'][si]
        valid = np.isfinite(T)
        dif = np.where(valid, R-T, np.nan)
        mae = np.nanmean(np.abs(dif), 0); sgn = np.nanmean(dif, 0)
        bnd = np.where(valid, err, np.nan)
        b_lam = np.nanmean(bnd, 0)
        row = dict(rel=str(rel), task=kern.SHORT[task], beta=src[1:].split('_n')[0], nu=src.split('_n')[1], seed=int(seed[4:]),
                   method=METHOD[kern.SHORT[task]], mae_per_lam=mae.tolist(), signed_per_lam=sgn.tolist(),
                   mae_lam1=float(mae[:N_LAM1].mean()), mae_all=float(mae.mean()),
                   signed_lam1=float(sgn[:N_LAM1].mean()), signed_all=float(sgn.mean()),
                   exact_err_bound_lam1=float(b_lam[:N_LAM1].mean()), exact_err_bound_all=float(b_lam.mean()),
                   exact_err_kind=e['kind'], n_invalid_exact=int((~valid).sum()))
        rows.append(row)
        if src == 'b2_ninf':
            tj = GRID/'training'/rel/'trace.jsonl'
            if tj.exists():
                ema = [json.loads(l) for l in tj.read_text().splitlines() if l.strip()]
                ema = [r for r in ema if r.get('weights') == 'ema']
                if ema:
                    logged = np.array(ema[-1]['mae'])
                    mine = np.abs(R-e['tref']).mean(0)
                    gate3.append(dict(rel=str(rel), step=ema[-1]['step'], max_abs_diff=float(np.abs(logged-mine).max()),
                                      max_rel_diff=float((np.abs(logged-mine)/np.maximum(logged, 1e-12)).max())))
    lam = next(iter(ex.values()))['lam']
    out = dict(description=__doc__.split('\n\n')[1], lam=lam.tolist(), n_lam1=N_LAM1, lam1_max=float(lam[N_LAM1-1]),
               tasks_covered={kern.SHORT[t]: METHOD[kern.SHORT[t]] for t in ex}, n_models=len(rows),
               gate3_gaussian_trace_log=dict(n_models=len(gate3), max_abs_diff=max((g['max_abs_diff'] for g in gate3), default=None),
                                             max_rel_diff=max((g['max_rel_diff'] for g in gate3), default=None), rows=gate3),
               models=rows)
    (HERE/'trace_quality_table.json').write_text(json.dumps(out, indent=1))
    print(len(rows), 'models;', 'gate3:', out['gate3_gaussian_trace_log']['n_models'], 'Gaussian models, max |logged - recomputed| MAE',
          out['gate3_gaussian_trace_log']['max_abs_diff'])
    draw(rows, 'mae_lam1', 'exact_err_bound_lam1', GRID/'heatmap_trace_mae_lam1.png',
         f'mean over the 13 λ ≤ {lam[N_LAM1-1]:.2f} of the per-λ MAE')
    draw(rows, 'mae_all', 'exact_err_bound_all', GRID/'heatmap_trace_mae.png', 'mean over all 29 λ (0.0039–999) of the per-λ MAE')


def draw(rows, metric, bmetric, out, what):
    vals = defaultdict(dict); bound = {}
    for r in rows:
        vals[(r['task'], r['beta'], r['nu'])][r['seed']] = r[metric]
        bound[(r['task'], r['beta'], r['nu'])] = r[bmetric]
    fig, axes = plt.subplots(2, 4, figsize=(19, 8.4))
    ratio = defaultdict(list)
    n_flag = 0
    for ax, short in zip(axes.flat, ['spiral', 'uniform', 'exp', 'crescent', 'gaussian4', 'spaghetti', 'sphere4']):
        M = np.full((len(BETAS), len(NUS)), np.nan)
        for i, b in enumerate(BETAS):
            for k, n in enumerate(NUS):
                s = vals.get((short, b, n), {})
                if s:
                    M[i, k] = np.mean(list(s.values()))
                    ref = vals.get((short, '2', 'inf'), {})
                    common = [x for x in s if x in ref]
                    if common:
                        ratio[(b, n)].append(np.log(np.mean([s[x] for x in common])/np.mean([ref[x] for x in common])))
        if np.isnan(M).all():
            ax.text(0.5, 0.5, 'exact trace not computed', ha='center', va='center', transform=ax.transAxes)
            ax.set_title(TASK_LABEL[short], fontsize=11); continue
        im = ax.imshow(M, cmap='viridis_r', aspect='auto')
        lo, hi = np.nanmin(M), np.nanmax(M)
        for i, b in enumerate(BETAS):
            for k, n in enumerate(NUS):
                s = vals.get((short, b, n), {})
                if not s:
                    ax.text(k, i, '—', ha='center', va='center', fontsize=9, color='0.4'); continue
                c = 'white' if (M[i, k]-lo)/(hi-lo+1e-12) > 0.55 else 'black'
                flag = bound[(short, b, n)] > 0.05*M[i, k]
                n_flag += flag
                ax.text(k, i-0.12, f'{M[i, k]:.3f}'+('*' if flag else ''), ha='center', va='center', fontsize=9, color=c)
                sub = f'±{np.std(list(s.values()), ddof=1):.3f}' if len(s) > 1 else ''
                if len(s) < 3:
                    sub += f'  n={len(s)}'
                ax.text(k, i+0.22, sub, ha='center', va='center', fontsize=6.5, color=c)
        ax.set_title(f'{TASK_LABEL[short]} — exact: {METHOD[short]}', fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    ax = axes.flat[-1]
    R = np.full((len(BETAS), len(NUS)), np.nan)
    for i, b in enumerate(BETAS):
        for k, n in enumerate(NUS):
            if ratio[(b, n)]:
                R[i, k] = np.exp(np.mean(ratio[(b, n)]))
    im = ax.imshow(R, cmap='viridis_r', aspect='auto')
    lo, hi = np.nanmin(R), np.nanmax(R)
    n_tasks = len({r['task'] for r in rows})
    for i, b in enumerate(BETAS):
        for k, n in enumerate(NUS):
            if np.isnan(R[i, k]):
                ax.text(k, i, '—', ha='center', va='center', fontsize=9, color='0.4'); continue
            c = 'white' if (R[i, k]-lo)/(hi-lo+1e-12) > 0.55 else 'black'
            ax.text(k, i-0.12, f'{R[i, k]:.2f}', ha='center', va='center', fontsize=9, color=c)
            if len(ratio[(b, n)]) < n_tasks:
                ax.text(k, i+0.22, f'{len(ratio[(b, n)])}/{n_tasks} tasks', ha='center', va='center', fontsize=6.5, color=c)
    ax.set_title(f'MAE / MAE(Gaussian cell), geom. mean over {n_tasks} tasks', fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    for ax in axes.flat:
        ax.set_xticks(range(len(NUS)), [f'ν={n}' if n != 'inf' else 'ν=∞' for n in NUS], fontsize=8)
        ax.set_yticks(range(len(BETAS)), [f'β={b}' for b in BETAS], fontsize=8)
    n_models = sum(len(v) for v in vals.values())
    fig.suptitle(f'Jacobian trace (Response) vs the exact trace for each model\'s own noise law: {what}\n'
                 f'(256 trace points, mean over seeds ± seed sd; {n_models} models; * = exact-side error bound > 5% of the value). '
                 'Lower = lighter.', fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(out, 'flagged cells:', n_flag)


if __name__ == '__main__':
    main()
