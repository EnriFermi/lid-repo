"""d-free surrogates of the clean-point LID error vs measured errors, winner beta x nu grid (no training).

Random variables: x = one of the 256 trace points (weight 1/256); lambda_k = protocol scale; seed in {0, 1, 2}.
Per model (task, cell, seed) and lambda_k, from jac_stats/ (J = d q_theta / d x at the clean point x):
  T      = tr J                                  plain Response
  S      = 3 tr J^2 - 2 tr J^3                   spectral readout tr h(J), h(m) = 3 m^2 - 2 m^3
  rho    = |J - J^2|_F^2 / |J|_F^2               relative idempotency defect
  slope  = central difference of T in log lambda; rs = slope^2 / T^2 (relative plateau slope); R = T - slope / 2 (Richardson)
Curves over lambda_k: mean over x.  Surrogates (d-free):
  F_A = min_k mean_x rho(x, lambda_k),  k_A = argmin;   F_B = min_k mean_x rs,  k_B = argmin   (k restricted to --kmax scales)
Measured (use d): mae_X(k) = mean_x |X - d| for X in {T, S, R};  e_T(k) = mean_x |T - T*| (T* = trace_exact);
  table = at_selected_table.json (rule lam1 / full): protocol_full_mae_test1000, trace_m256 at the supervised lambda*.
  python -B check.py [--kmax 13]  -> check_k<kmax>.json + stdout
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr, pearsonr

HERE = Path(__file__).resolve().parent
G = HERE.parent/'gent_grid_winner'
sys.path.insert(0, str(G))
from at_selected_common import TASKS, D_TASK, NUS, BETAS, TASK_DIR   # noqa

p = argparse.ArgumentParser(); p.add_argument('--kmax', type=int, default=13); a = p.parse_args()
KM = a.kmax
tab = {(r['rule'], r['rel']): r for r in json.loads((G/'at_selected_table.json').read_text())['models']}
CELLS = [(b, n) for b in BETAS for n in NUS]


def nm(v, axis=0):
    return np.nanmean(np.where(np.isfinite(v), v, np.nan), axis=axis)


rows = {}
pooled = dict(rho=[], rs=[], maeT=[], eT=[], maeS=[], task=[])
for task, _ in TASKS:
    d = D_TASK[task]
    z = np.load(G/'trace_exact'/f'{task}.npz'); tsrc = [str(s) for s in z['sources']]
    for b, n in CELLS:
        src = f'b{b}_n{n}'
        Tstar = z['T'][tsrc.index(src)]
        for s in (0, 1, 2):
            f = HERE/'jac_stats'/f'{src}__seed{s}__{task}.npz'
            if not f.exists():
                continue
            j = np.load(f)
            lam = j['lam']; ll = np.log(lam)
            T = j['p1'].astype(np.float64); S = 3*j['p2'].astype(np.float64)-2*j['p3'].astype(np.float64)
            rho = j['dfc'].astype(np.float64)/np.maximum(j['fro'].astype(np.float64), 1e-30)
            sl = np.gradient(T, ll, axis=1)
            rs = sl**2/np.maximum(T**2, 1e-12)
            R = T-sl/2
            c = dict(rho=nm(rho), rs=nm(rs), dfc=nm(j['dfc'].astype(np.float64)), maeT=nm(np.abs(T-d)), maeS=nm(np.abs(S-d)), maeR=nm(np.abs(R-d)),
                     maeN=nm(np.abs(j['nhalf']-d)), eT=nm(np.abs(T-Tstar)), asym=nm(j['asym']/np.maximum(j['fro'], 1e-30)))
            kA = int(np.argmin(c['rho'][:KM])); kB = int(np.argmin(c['rs'][:KM])); kO = int(np.argmin(c['maeT'][:KM]))
            rel = f'{src}/seed{s}/{TASK_DIR[task]}'
            t1, tf = tab[('lam1', rel)], tab[('full', rel)]
            rows[(task, b, n, s)] = dict(
                F_A=c['rho'][kA], kA=kA, lamA=lam[kA], F_B=c['rs'][kB], kB=kB, lamB=lam[kB],
                maeT_A=c['maeT'][kA], maeS_A=c['maeS'][kA], maeN_A=c['maeN'][kA], eT_A=c['eT'][kA],
                maeT_B=c['maeT'][kB], maeR_B=c['maeR'][kB], eT_B=c['eT'][kB],
                maeT_or=c['maeT'][kO], maeS_or=float(np.min(c['maeS'][:KM])), k_or=kO,
                k_sup=int(t1['selected_index']), maeT_sup=c['maeT'][int(t1['selected_index'])], maeS_sup=c['maeS'][int(t1['selected_index'])],
                tab_full_lam1=t1['protocol_full_mae_test1000'], tab_trace_lam1=t1['trace_m256'],
                tab_full_full=tf['protocol_full_mae_test1000'], tab_trace_full=tf['trace_m256'],
                rho_sup=c['rho'][int(t1['selected_index'])], asym_A=c['asym'][kA], gate=float(j['gate']))
            for k in range(KM):
                pooled['rho'].append(c['rho'][k]); pooled['rs'].append(c['rs'][k]); pooled['maeT'].append(c['maeT'][k])
                pooled['eT'].append(c['eT'][k]); pooled['maeS'].append(c['maeS'][k]); pooled['task'].append(task)
print('models', len(rows), 'max gate', max(r['gate'] for r in rows.values()))
out = dict(kmax=KM, n_models=len(rows))

# pooled over (model, lambda_k <= kmax): the analogue of the Stein-Fisher c fit (r = 0.03)
P = {k: np.array(v) for k, v in pooled.items()}
ok = np.isfinite(np.log(P['rho']))&np.isfinite(np.log(P['maeT']))&np.isfinite(np.log(P['eT']))&np.isfinite(np.log(P['rs']))
print('\npooled over (task, cell, seed, lambda_k), n =', int(ok.sum()))
out['pooled'] = {}
for sname in ('rho', 'rs'):
    for tname in ('maeT', 'eT', 'maeS'):
        x, y = np.log(P[sname][ok]), np.log(P[tname][ok])
        wt = [spearmanr(x[P['task'][ok] == t], y[P['task'][ok] == t])[0] for t, _ in TASKS]
        out['pooled'][f'{sname}~{tname}'] = dict(pearson_log=pearsonr(x, y)[0], spearman=spearmanr(x, y)[0], within_task_spearman=wt)
        print(f'  log {sname:4s} vs log {tname:5s}: Pearson {pearsonr(x, y)[0]:+.3f}  Spearman {spearmanr(x, y)[0]:+.3f}  within-task Spearman '
              + ' '.join(f'{v:+.2f}' for v in wt))

# per cell (mean over seeds)
def cell(task, key):
    return np.array([np.mean([rows[(task, b, n, s)][key] for s in (0, 1, 2) if (task, b, n, s) in rows]) for b, n in CELLS])

print('\nper task, over the 24 cells (seed means).  Spearman of the surrogate with measured quantities; chosen cell and regret')
out['tasks'] = {}
TARGETS = ['maeT_A', 'maeS_A', 'eT_A', 'maeT_or', 'tab_full_lam1', 'tab_trace_lam1', 'tab_full_full', 'tab_trace_full']
for sname, own in (('F_A', ['maeT_A', 'maeS_A']), ('F_B', ['maeT_B', 'maeR_B'])):
    print(f'\nsurrogate {sname}')
    print('task       ' + ' '.join(f'{t:>14s}' for t in TARGETS))
    cn = lambda i: f'b{CELLS[i][0]}_n{CELLS[i][1]}'
    for task, _ in TASKS:
        F = cell(task, sname)
        sp = [spearmanr(F, cell(task, t.replace('_A', '_'+sname[-1]) if t.endswith('_A') and sname == 'F_B' and t != 'maeS_A' else t))[0] for t in TARGETS]
        out['tasks'].setdefault(task, {})[sname] = dict(spearman=dict(zip(TARGETS, sp)), argmin=cn(int(np.argmin(F))))
        print(f'{task:10s} ' + ' '.join(f'{v:+14.2f}' for v in sp))
    print('  cell chosen by argmin F; for each measured target: best cell, target(chosen)/target(best), rank of chosen among 24')
    for task, _ in TASKS:
        F = cell(task, sname); i = int(np.argmin(F)); line = f'    {task:10s} F-> {cn(i):9s}'
        for tg in ['tab_full_lam1', 'tab_trace_lam1'] + own:
            m = cell(task, tg); ib = int(np.argmin(m))
            out['tasks'][task][sname][tg] = dict(best=cn(ib), regret=m[i]/m[ib], rank=int((m < m[i]).sum())+1, median_regret=float(np.median(m)/m[ib]))
            line += f' | {tg}: {cn(ib):9s} x{m[i]/m[ib]:5.2f} r{int((m < m[i]).sum())+1:2d} (median cell x{np.median(m)/m[ib]:.2f})'
        print(line)
    # beta = 2 row only: nu argmin
    print('  beta = 2 row, nu chosen by the surrogate / by tab_full_lam1 / by own pipeline (second own readout):')
    for task, _ in TASKS:
        F = cell(task, sname)[:6]; m = cell(task, 'tab_full_lam1')[:6]; mo = cell(task, own[1])[:6]
        out['tasks'][task][sname]['beta2'] = dict(nu_F=NUS[int(np.argmin(F))], nu_table=NUS[int(np.argmin(m))], nu_own=NUS[int(np.argmin(mo))],
                                                  spearman_table=spearmanr(F, m)[0], spearman_own=spearmanr(F, mo)[0])
        print(f'    {task:10s} {NUS[int(np.argmin(F))]:>4s} / {NUS[int(np.argmin(m))]:>4s} / {NUS[int(np.argmin(mo))]:>4s}   Spearman(F, table) {spearmanr(F, m)[0]:+.2f}  (F, own) {spearmanr(F, mo)[0]:+.2f}')

# d-free pipeline quality: geometric mean over cells of MAE ratios
print('\nMAE of d-free pipelines vs supervised lambda* (rule lam1) and oracle lambda, 256 points; geometric mean over 24 cells x 3 seeds')
out['pipelines'] = {}
for task, _ in TASKS:
    r = [v for k, v in rows.items() if k[0] == task]
    gm = lambda key: float(np.exp(np.mean(np.log([max(x[key], 1e-12) for x in r]))))
    o = {k: gm(k) for k in ('maeT_sup', 'maeS_sup', 'maeT_or', 'maeS_or', 'maeT_A', 'maeS_A', 'maeN_A', 'maeT_B', 'maeR_B')}
    o['lamA_median'] = float(np.median([x['lamA'] for x in r])); o['lamB_median'] = float(np.median([x['lamB'] for x in r]))
    o['lam_sup_median'] = float(np.median([x['k_sup'] for x in r])); o['kA_median'] = float(np.median([x['kA'] for x in r]))
    out['pipelines'][task] = o
    print(f"{task:10s} T@sup {o['maeT_sup']:.3f}  S@sup {o['maeS_sup']:.3f} | T@oracle {o['maeT_or']:.3f}  S@oracle {o['maeS_or']:.3f} | "
          f"T@A {o['maeT_A']:.3f}  S@A {o['maeS_A']:.3f}  rank@A {o['maeN_A']:.3f} | T@B {o['maeT_B']:.3f}  R@B {o['maeR_B']:.3f} | "
          f"median k: sup {o['lam_sup_median']:.0f}  A {o['kA_median']:.0f}  lamB {o['lamB_median']:.3g}")
out['rows'] = {'|'.join(map(str, k)): {kk: float(vv) for kk, vv in v.items()} for k, v in rows.items()}
(HERE/f'check_k{KM}.json').write_text(json.dumps(out, indent=1, default=float))
