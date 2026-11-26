"""All twelve beta x nu heatmaps of the winner grid for ONE task in a single figure (pure replot, no new computation).

Rows beta = 2, 3, 4, 8 (+ the ball row, beta = inf, only where the quantity exists for the ball), columns
nu = 2.5, 3, 5, 10, 30, inf.  Colour and big number = mean over the seeds available; small text = seed sd (n when fewer
than 3 seeds).  Each panel has its own colour scale; viridis_r, lower = lighter.  Number formats as the per-metric
scripts (plot_heatmap.py, trace_exact/trace_quality.py, plot_loss_heatmap.py, loss_exact/plot_unlearned.py).

Panels (row-major, 3 x 4):
  1  Full test MAE, lambda held-out-selected among all 29 scales            results_table.json        full_mae
  2  Full test MAE, lambda selected among lambda <= 1                       results_table_lam1.json   full_mae
  3  Response test MAE, all 29 scales (ball included)                       results_table.json        response_mae
  4  Response test MAE, lambda <= 1 (ball included)                         results_table_lam1.json   response_mae
  5  Jacobian-trace MAE vs the exact trace of the model's own noise, mean over the 13 lambda <= 0.81
                                                                            trace_exact/trace_quality_table.json  mae_lam1
     (* = exact-side error bound > 5% of the value, as in trace_quality.py)
  6  the same, mean over all 29 lambda                                      ... mae_all
  7  held-out loss, velocity head (raw)                                     loss_table.json  velocity
  8  held-out loss, score head (raw; no ball)                               loss_table.json  score
  9  unlearned fraction U = (L - L*)/(L0 - L*), velocity head, all scales   shown as 1000 U
 10  the same, score head
 11  U, velocity head, matched-scale bin lambda * s_d < 0.1
 12  U, score head, same bin
 Sources of 9-10: loss_exact/full64k/report.json (U_64k: all 1000 points x 64 draws = 64,000 draws per model) when it
 covers every model of the task for that head, otherwise loss_normalized_table.json (4096-draw subsample, which
 under-samples the heavy-tailed excess).  full64k has only the overall U (no bins), so 11-12 always come from the
 subsample (bins_matched[0]); the panel title says which source is used.

  python -B plot_task_panel.py [--task gaussian4]  ->  <task>_all_heatmaps.png
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
TASKS = {'spiral': ('e1_spiral_pca', 'spiral (d = 1)'), 'uniform': ('e2_uniform_pca', 'uniform (d = 20)'),
         'exp': ('e6_exp_pca', 'exp (d = 2)'), 'crescent': ('e7_crescent_moon_radius3.0', 'crescent (d = 3)'),
         'gaussian4': ('e8_gaussian4_pca', 'gaussian4 (d = 5)'), 'spaghetti': ('e8_spaghetti_pca', 'spaghetti (d = 1)'),
         'sphere4': ('e8_sphere4_pca', 'sphere4 (d = 5)')}
NUS = ['2.5', '3', '5', '10', '30', 'inf']
BETAS = ['2', '3', '4', '8', 'inf']


def collect(rows, task_value, get, task_field='task'):
    """(beta, nu) -> {seed: value} for the rows of one task; get(row) returns the value or None."""
    vals = defaultdict(dict)
    for r in rows:
        if r[task_field] != task_value:
            continue
        v = get(r)
        if v is not None:
            vals[(r['beta'], r['nu'])][r['seed']] = v
    return vals


def f3(v):
    return f'{v:.3f}'


def f_loss(v):
    return f'{v:.3f}' if abs(v) < 10 else f'{v:.1f}'


def f_u(v):
    return f'{v:.2f}' if abs(v) < 10 else f'{v:.1f}'


def sd3(s):
    return f'±{s:.3f}'


def sd2g(s):
    return f'±{s:.2g}'


def panel(ax, fig, vals, title, fmt, sdfmt, flags=None):
    betas = [b for b in BETAS if b != 'inf' or vals.get(('inf', 'inf'))]
    M = np.full((len(betas), len(NUS)), np.nan)
    for i, b in enumerate(betas):
        for k, n in enumerate(NUS):
            s = vals.get((b, n))
            if s:
                M[i, k] = np.mean(list(s.values()))
    im = ax.imshow(M, cmap='viridis_r', aspect='auto')
    lo, hi = np.nanmin(M), np.nanmax(M)
    for i, b in enumerate(betas):
        for k, n in enumerate(NUS):
            s = vals.get((b, n))
            if not s:
                ax.text(k, i, '—', ha='center', va='center', fontsize=9, color='0.4'); continue
            c = 'white' if (M[i, k]-lo)/(hi-lo+1e-12) > 0.55 else 'black'
            star = '*' if flags is not None and flags.get((b, n), False) else ''
            ax.text(k, i-0.12, fmt(M[i, k])+star, ha='center', va='center', fontsize=9, color=c)
            sub = sdfmt(np.std(list(s.values()), ddof=1)) if len(s) > 1 else ''
            if len(s) < 3:
                sub += f'  n={len(s)}'
            ax.text(k, i+0.22, sub, ha='center', va='center', fontsize=6.5, color=c)
    ax.set_xticks(range(len(NUS)), [f'ν={n}' if n != 'inf' else 'ν=∞' for n in NUS], fontsize=8)
    ax.set_yticks(range(len(betas)), [f'β={b}' if b != 'inf' else 'ball' for b in betas], fontsize=8)
    ax.set_title(title, fontsize=9.5)
    return fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--task', default='gaussian4', choices=list(TASKS))
    task = ap.parse_args().task
    key, label = TASKS[task]

    res = json.loads((HERE/'results_table.json').read_text())
    res1 = json.loads((HERE/'results_table_lam1.json').read_text())
    tq = json.loads((HERE/'trace_exact'/'trace_quality_table.json').read_text())
    loss = json.loads((HERE/'loss_table.json').read_text())
    norm = json.loads((HERE/'loss_normalized_table.json').read_text())
    f64_path = HERE/'loss_exact'/'full64k'/'report.json'
    f64 = json.loads(f64_path.read_text())['models'] if f64_path.exists() else []
    for r in f64:
        r['beta'], r['nu'] = r['src'][1:].split('_n')
    assert norm['bins']['names'][0] == '< 0.1'
    lam1_max = tq['lam1_max']; n_lam1 = tq['n_lam1']; n_lam = len(tq['lam'])
    sel = {r['rel']: r['selected_index'] for r in res if r['task'] == key}
    same_sel = all(sel.get(r['rel']) == r['selected_index'] for r in res1 if r['task'] == key)
    same_note = (f'  Panels 1 = 2 and 3 = 4: every held-out-selected λ is already ≤ 1 (max '
                 f'{max(r["selected_lambda"] for r in res if r["task"] == key):.3g}).' if same_sel else '')

    get = lambda k: (lambda r: r.get(k))
    trace_flag = {}
    for r in tq['models']:
        if r['task'] == task:
            for m, b in (('mae_lam1', 'exact_err_bound_lam1'), ('mae_all', 'exact_err_bound_all')):
                trace_flag.setdefault(m, {})[(r['beta'], r['nu'])] = r[b]

    def flags(metric, vals):
        bound = trace_flag.get(metric, {})
        return {c: bound[c] > 0.05*np.mean(list(s.values())) for c, s in vals.items() if c in bound}

    def u_vals(head):
        """Overall U (x 1000): 64k draws if full64k covers every subsample model of this task and head, else subsample."""
        sub = collect(norm['models'], task, lambda r: 1000*r[head]['U'] if head in r and r[head]['U'] is not None else None)
        full = collect(f64, task, lambda r: 1000*r[head]['U_64k'] if head in r else None)
        covered = bool(sub) and all(c in full and set(s) <= set(full[c]) for c, s in sub.items())
        return (full, '64k draws') if covered else (sub, '4096-draw subsample, values underestimated')

    def u_bin(head):
        return collect(norm['models'], task, lambda r: (1000*r[head]['bins_matched'][0]['U']
                                                        if head in r and r[head]['bins_matched'][0]['U'] is not None else None))

    tr1 = collect(tq['models'], task, get('mae_lam1'))
    tra = collect(tq['models'], task, get('mae_all'))
    uv, uv_src = u_vals('velocity')
    us, us_src = u_vals('score')
    sub_note = '4096-draw subsample, values underestimated'
    P = [
        (collect(res, key, get('full_mae')), 'Full test MAE\nλ selected over all 29 scales', f3, sd3, None),
        (collect(res1, key, get('full_mae')), 'Full test MAE\nλ selected among λ ≤ 1 only', f3, sd3, None),
        (collect(res, key, get('response_mae')), 'Response test MAE\nλ selected over all 29 scales', f3, sd3, None),
        (collect(res1, key, get('response_mae')), 'Response test MAE\nλ selected among λ ≤ 1 only', f3, sd3, None),
        (tr1, f'Jacobian-trace MAE vs exact trace (own noise)\nmean over the {n_lam1} λ ≤ {lam1_max:.2f}', f3, sd3,
         flags('mae_lam1', tr1)),
        (tra, f'Jacobian-trace MAE vs exact trace (own noise)\nmean over all {n_lam} λ', f3, sd3, flags('mae_all', tra)),
        (collect(loss, key, get('velocity')), 'Held-out loss, velocity head (target X − Z)\nraw', f_loss, sd2g, None),
        (collect(loss, key, get('score')), 'Held-out loss, score head (target ψ(Z))\nraw', f_loss, sd2g, None),
        (uv, f'Unlearned fraction 1000·U, velocity head\nall scales ({uv_src})', f_u, sd2g, None),
        (us, f'Unlearned fraction 1000·U, score head\nall scales ({us_src})', f_u, sd2g, None),
        (u_bin('velocity'), f'1000·U, velocity head, matched bin λ·s_d < 0.1\n({sub_note})', f_u, sd2g, None),
        (u_bin('score'), f'1000·U, score head, matched bin λ·s_d < 0.1\n({sub_note})', f_u, sd2g, None),
    ]

    fig, axes = plt.subplots(3, 4, figsize=(21, 14), layout='constrained')
    fig.get_layout_engine().set(h_pad=0.12, hspace=0.06, rect=(0, 0.018, 1, 0.982))   # bottom strip: footnote
    cbars = [panel(ax, fig, vals, f'{j+1}. {title}', fmt, sdfmt, fl)
             for j, (ax, (vals, title, fmt, sdfmt, fl)) in enumerate(zip(axes.flat, P))]
    for ax in axes[1, 2:]:
        ax.set_xlabel(' ', fontsize=10)                       # reserves a line for the caveat under panels 7-8
    fig.suptitle(f'{label}: all metrics over the β×ν grid, mean over 3 seeds ± seed sd; lower = lighter', fontsize=14)
    fig.canvas.draw()
    fig.set_layout_engine('none')                             # freeze positions, then place the spanning caveat line
    lab = fig.transFigure.inverted().transform(axes[1, 2].xaxis.label.get_window_extent())
    x0, x1 = axes[1, 2].get_position().x0, cbars[7].ax.get_position().x1
    fig.text((x0+x1)/2, lab[:, 1].mean(), 'Panels 7–8: raw losses have source-specific Bayes floors and are not comparable '
             'across sources (only across seeds within a cell).', ha='center', va='center', fontsize=9.5, color='firebrick')
    fig.text(0.5, 0.004, 'U = (L − L*)/(L₀ − L*): L* = Bayes floor of the same source, L₀ = best constant predictor; shown as '
             '1000·U (1.00 = 0.1%).  * = exact-trace error bound > 5% of the value.  — = not defined for that source.  '
             'Winner recipe, EMA weights at step 70k.'+same_note, ha='center', va='bottom', fontsize=9, color='0.25')
    out = HERE/f'{task}_all_heatmaps.png'
    fig.savefig(out, dpi=120)
    print(out, '| U velocity:', uv_src, '| U score:', us_src)


if __name__ == '__main__':
    main()
