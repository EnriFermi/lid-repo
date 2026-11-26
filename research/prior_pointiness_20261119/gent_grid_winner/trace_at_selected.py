"""Jacobian-trace error and the exact estimator's bias AT THE LAMBDA EACH MODEL SELECTED (not averaged over lambda).

Random variables: x = one of the 256 trace points (test rows 0..255 of the task, protocol test order; every point has the
same true LID d of the task), each point weight 1/256; lambda* = the model's selected scale (selected_index of
results_table.json = rule 'full', results_table_lam1.json = rule 'lam1'; Full selects on the held-out split and Response
is read at the same index, the ball selects by Response).  Per model:
  T_model(x, lambda*) = runs/<rel>/test_scale_curves.npz common_response[x, k*]   (protocol Response = exact tr dq/dy)
  T_exact(x, lambda*) = trace_exact/<task>.npz T[source, x, k*]                    (exact trace for the model's own noise law)
  e_T  = mean_x |T_model - T_exact|        (the trace error at lambda*; = trace_quality_table mae_per_lam[k*])
  b    = mean_x |T_exact - d|              (bias of the exact estimator itself at lambda*)
  m256 = mean_x |T_model - d|              (the model's own LID error at lambda* on the same points)
  signed versions (mean of the differences) and cancel_frac = fraction of points with sign(T_model - T_exact) opposite to
  sign(T_exact - d) (the model error pulls back toward d).  Means use the points where T_exact is finite (uniform has a
  few non-finite Monte Carlo values); n_valid is stored, m256_all uses all 256 points.  exact_err = mean_x of the exact-side
  error estimate at k* (Monte Carlo SE or |T(n) - T(n/2)|); '*' in the plots when exact_err > 5% of the plotted value.
The ball (beta = inf) has no exact trace (its kernel has no score): e_T and b are None, only m256.
Gates:
  (1) e_T == trace_quality_table mae_per_lam[k*] (same arrays);
  (2) common_response[0:256, k*] vs training/<rel>/trace/step0070000.npz ema_response[:, k*] (the training-time trace log,
      computed independently on the same weights and points);
  (3) common_response[0:256, k*] vs test_predictions.npz response[0:256] (the protocol's Response at its selected lambda;
      rule full, and rule lam1 where the index did not change);
  (4) Gaussian cells: trace.jsonl last EMA row mae[k*] vs mean_x |T_model - Tref| (Tref = seed_pilot exact Gaussian trace),
      and vs e_T.
Ranking (stored under notes.trace_ranking): per task and rule, Spearman correlation over the 24 (beta, nu) cells between the
seed-mean e_T(lambda*) and the seed-mean protocol test MAE (Response and Full, 1000 test points, results tables), and the
same for m256 and b.

  python -B trace_at_selected.py   -> at_selected_table.json (trace_* fields), heatmap_trace_at_selected{,_lam1}.png,
                                      heatmap_trace_exactbias_at_selected{,_lam1}.png
"""
from collections import defaultdict
import json
import sys

import numpy as np
from scipy.stats import rankdata, spearmanr

from at_selected_common import (HERE, BETAS, NUS, RULE_NOTE, TASKS, TASK_DIR, D_TASK, protocol_t, selection_rows,
                                update_table, write_table, heatmap)

sys.path.insert(0, str(HERE/'trace_exact'))


def load_exact():
    ex = {}
    for task, _ in TASKS:
        z = np.load(HERE/'trace_exact'/f'{task}.npz')
        ex[task] = dict(T=z['T'], err=z['err'], sources=[str(s) for s in z['sources']], lam=z['lam'], tref=z['Tref_gauss'])
    return ex


def main():
    ex = load_exact()
    tq = {r['rel']: r for r in json.loads((HERE/'trace_exact'/'trace_quality_table.json').read_text())['models']}
    out, gates = [], defaultdict(list)
    cache = {}
    for rule, r in selection_rows():
        task, src, rel, k = r['task'], r['src'], r['rel'], int(r['selected_index'])
        run = HERE/'runs'/rel
        if rel not in cache:
            z = np.load(run/'test_scale_curves.npz'); tp = np.load(run/'test_predictions.npz')
            cache[rel] = dict(R=z['common_response'][:256].astype(np.float64), lam=z['common_scales'],
                              target=tp['target'][:256].astype(np.float64), resp=tp['response'][:256].astype(np.float64))
            tr = HERE/'training'/rel/'trace'/'step0070000.npz'
            cache[rel]['ema'] = np.load(tr)['ema_response'].astype(np.float64) if tr.exists() else None
        c = cache[rel]
        lam = float(c['lam'][k])
        assert abs(lam-r['selected_lambda']) <= 1e-12*lam, (rel, lam, r['selected_lambda'])
        d = D_TASK[task]
        assert np.all(c['target'] == d), (rel, np.unique(c['target']))
        R = c['R'][:, k]
        t_star, cond = protocol_t(lam)
        row = dict(rule=rule, rel=rel, task=task, beta=r['beta'], nu=r['nu'], seed=r['seed'], d=d,
                   selected_index=k, selected_lambda=lam, t_star=t_star, condition_999t=cond,
                   protocol_full_mae_test1000=r['full_mae'], protocol_response_mae_test1000=r['response_mae'],
                   trace_m256_all=float(np.abs(R-d).mean()))
        if r['beta'] != 'inf':
            e = ex[task]; si = e['sources'].index(src)
            assert np.allclose(e['lam'], c['lam'], rtol=1e-12)
            T, err = e['T'][si][:, k], e['err'][si][:, k]
            v = np.isfinite(T)
            dm, db = (R-T)[v], (T-d)[v]
            row.update(trace_e_T=float(np.abs(dm).mean()), trace_e_T_signed=float(dm.mean()),
                       trace_b=float(np.abs(db).mean()), trace_b_signed=float(db.mean()),
                       trace_m256=float(np.abs(R[v]-d).mean()), trace_m256_signed=float((R[v]-d).mean()),
                       trace_cancel_frac=float((np.sign(dm) == -np.sign(db)).mean()),
                       trace_exact_err=float(err[v].mean()), trace_n_valid=int(v.sum()))
            g1 = abs(row['trace_e_T']-tq[rel]['mae_per_lam'][k])
            gates['1_eT_vs_trace_quality_table'].append(g1)
            row['trace_gate1_absdiff'] = g1
        else:
            row.update(trace_e_T=None, trace_b=None, trace_m256=row['trace_m256_all'], trace_n_valid=256)
        if c['ema'] is not None:
            g2 = float(np.abs(c['ema'][:, k]-R).max())
            gates['2_response_vs_training_trace_log_maxabs'].append(g2); row['trace_gate2_maxabs'] = g2
        if rule == 'full' or r['selected_index'] == r.get('original_index'):
            g3 = float(np.abs(c['resp']-R).max())
            gates['3_response_vs_protocol_response_maxabs'].append(g3); row['trace_gate3_maxabs'] = g3
        if src == 'b2_ninf':
            ema = [json.loads(l) for l in (HERE/'training'/rel/'trace.jsonl').read_text().splitlines() if l.strip()]
            ema = [q for q in ema if q.get('weights') == 'ema']
            assert ema[-1]['step'] == 70000
            logged = float(ema[-1]['mae'][k])
            mine = float(np.abs(R-ex[task]['tref'][:, k]).mean())
            gates['4a_gauss_logged_mae_vs_Tref_absdiff'].append(abs(logged-mine))
            gates['4b_gauss_logged_mae_vs_eT_absdiff'].append(abs(logged-row['trace_e_T']))
            row['trace_gate4_logged_mae'] = logged; row['trace_gate4_mae_vs_Tref'] = mine
        out.append(row)
    gsum = {k: dict(n=len(v), max=float(np.max(v)), median=float(np.median(v))) for k, v in gates.items()}
    print(json.dumps(gsum, indent=1))
    table = update_table(out, 'trace')
    table['notes']['trace_description'] = __doc__
    table['notes']['trace_gates'] = gsum
    table['notes']['trace_ranking'] = ranking(table['models'])
    write_table(table)
    plots(table['models'])


def cellmeans(rows, rule, key):
    v = defaultdict(list)
    for r in rows:
        if r['rule'] == rule and r.get(key) is not None:
            v[(r['task'], r['beta'], r['nu'])].append(r[key])
    return {k: float(np.mean(a)) for k, a in v.items()}


def ranking(rows):
    """Per task and rule, Spearman over the 24 (beta, nu) cells (seed means) between the protocol test MAE (Response, Full;
    1000 test points) and: e_T(lambda*), b(lambda*), e_T + b (the triangle bound of m256, i.e. errors that add), m256 (the
    same LID error on the 256 trace points, a consistency check), and the window-averaged trace errors of
    trace_quality_table (mae_all over 29 lambda, mae_lam1 over the 13 lambda <= 0.81).  cancel_share = (e_T + b - m256) /
    (e_T + b): the share of the additive bound removed because the model's trace error and the exact bias have opposite
    signs (0 = they add, 1 = they cancel completely)."""
    tq = {r['rel']: r for r in json.loads((HERE/'trace_exact'/'trace_quality_table.json').read_text())['models']}
    res = {}
    for rule in ('full', 'lam1'):
        R = [dict(r, trace_eT_plus_b=r['trace_e_T']+r['trace_b'], trace_window_mae_all=tq[r['rel']]['mae_all'],
                  trace_window_mae_lam1=tq[r['rel']]['mae_lam1'],
                  trace_cancel_share=(r['trace_e_T']+r['trace_b']-r['trace_m256'])/(r['trace_e_T']+r['trace_b']))
             for r in rows if r['rule'] == rule and r.get('trace_e_T') is not None]
        keys = ('trace_e_T', 'trace_b', 'trace_eT_plus_b', 'trace_m256', 'trace_window_mae_all', 'trace_window_mae_lam1',
                'trace_cancel_share', 'protocol_response_mae_test1000', 'protocol_full_mae_test1000')
        cm = {k: cellmeans(R, rule, k) for k in keys}
        per = {}
        cells = [(b, n) for b in BETAS for n in NUS]
        for task, _ in TASKS:
            vec = {k: np.array([cm[k].get((task, b, n), np.nan) for b, n in cells]) for k in keys}
            sp = lambda a, c: float(spearmanr(a, c, nan_policy='omit').statistic)   # noqa: E731
            per[task] = {f'spearman_{k[6:] if k.startswith("trace_") else k}_vs_{tgt}': sp(vec[k], vec[f'protocol_{tgt}_mae_test1000'])
                         for k in keys[:6] for tgt in ('response', 'full')}
            per[task]['cancel_share_median_over_cells'] = float(np.nanmedian(vec['trace_cancel_share']))
            # rank gap = rank(e_T) - rank(Response MAE) over the 24 cells (rank 1 = lowest): > 0 when the LID error ranks
            # better than the trace error; compared with the cancellation share
            gap = rankdata(vec['trace_e_T'])-rankdata(vec['protocol_response_mae_test1000'])
            cs = vec['trace_cancel_share']
            per[task]['rank_gap'] = dict(
                spearman_gap_vs_cancel_share=sp(gap, cs),
                cancel_share_mean_gap_ge_8=float(cs[gap >= 8].mean()) if (gap >= 8).any() else None,
                cancel_share_mean_gap_le_minus8=float(cs[gap <= -8].mean()) if (gap <= -8).any() else None,
                cancel_share_mean_abs_gap_lt_8=float(cs[np.abs(gap) < 8].mean()),
                cells_abs_gap_ge_8=[dict(cell=f'b{cells[i][0]}_n{cells[i][1]}', gap=int(gap[i]), e_T=round(float(vec['trace_e_T'][i]), 4),
                                         b=round(float(vec['trace_b'][i]), 4), response_mae=round(float(vec['protocol_response_mae_test1000'][i]), 4),
                                         cancel_share=round(float(cs[i]), 3)) for i in np.argsort(-np.abs(gap)) if abs(gap[i]) >= 8])
            per[task]['cells'] = {f'b{b}_n{n}': {k.replace('trace_', '').replace('protocol_', '').replace('_test1000', ''): round(float(vec[k][i]), 4)
                                                 for k in keys} for i, (b, n) in enumerate(cells)}
        res[rule] = per
    return res


def plots(rows):
    betas = BETAS+['inf']
    for rule, suf in (('full', ''), ('lam1', '_lam1')):
        R = [r for r in rows if r['rule'] == rule]
        for key, out, what in (
                ('trace_e_T', f'heatmap_trace_at_selected{suf}.png',
                 'e_T(λ*) = mean over the 256 trace points of |T_model(x, λ*) − T_exact(x, λ*)|  (Jacobian trace (Response) vs the '
                 'exact trace of the model\'s own noise law)'),
                ('trace_b', f'heatmap_trace_exactbias_at_selected{suf}.png',
                 'b(λ*) = mean over the 256 trace points of |T_exact(x, λ*) − d|  (bias of the EXACT estimator itself; depends only '
                 'on task, source and λ*: the seed sd comes from different λ* across seeds)')):
            vals = defaultdict(dict); flags = {}
            for r in R:
                if r.get(key) is None:
                    continue
                vals[(r['task'], r['beta'], r['nu'])][r['seed']] = r[key]
            for (task, b, n), s in vals.items():
                errs = [r['trace_exact_err'] for r in R if (r['task'], r['beta'], r['nu']) == (task, b, n)]
                flags[(task, b, n)] = np.mean(errs) > 0.05*np.mean(list(s.values()))
            n_models = sum(len(v) for v in vals.values())
            title = (f'{what}\nat the λ each model selected ({RULE_NOTE[rule]}; Full selects on the held-out split, Response read at '
                     f'the same index), mean over seeds ± seed sd; {n_models} models; ball: no exact trace (—).\n'
                     '* = exact-side error estimate > 5% of the value.  Lower = lighter.')
            heatmap(vals, betas, HERE/out, title, flags=flags, dash_rows=('inf',),
                    ratio_title='value / value(Gaussian cell), geom. mean over tasks')


if __name__ == '__main__':
    main()
