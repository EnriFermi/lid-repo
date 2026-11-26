"""Collect per-model quantities -> collect.npz-like pickle (collect.pkl).
Per model (task, beta, nu, seed): exc_norm per draw = t^2 (|v_theta - v*|^2 - V)/30 (V = MC variance of v*, 0 for quadrature
tasks), lambda per draw = (1-t)/t; gate: mean over draws of (|v_theta - v*|^2 - V)/30 == loss_normalized_table velocity.exc.
Per model: e_T(lambda_k) = mean_x |T_theta(x, lambda_k) - T*(x, lambda_k)| over the 256 trace points with finite T*.
"""
import json, pickle, sys
from pathlib import Path
import numpy as np

G = Path('/home/coder/project/lid-repo/paper/notes/prior_pointiness_20261119/gent_grid_winner')
sys.path.insert(0, str(G))
from at_selected_common import TASKS, TASK_DIR, D_TASK, NUS, selection_rows   # noqa
LE = G/'loss_exact'
SRCS = [f'b{b}_n{n}' for b in ['2', '3', '4', '8'] for n in NUS]

lnt = {r['rel']: r for r in json.loads((G/'loss_normalized_table.json').read_text())['models']}
out = dict(models={}, trace={})
gate = []
for task, _ in TASKS:
    dr = np.load(LE/f'draws_{TASK_DIR[task]}.npz')
    t = dr['t'].astype(np.float64).reshape(-1)
    lam = (1-t)/t
    srcs = list(dr['sources'])
    z = np.load(G/'trace_exact'/f'{task}.npz')
    tsrc = [str(s) for s in z['sources']]
    for src in SRCS:
        E = np.load(LE/'exact'/task/f'{src}.npz')
        ev = E['vstar'].reshape(-1, 30); V = E['var_v'].reshape(-1)
        Tstar = z['T'][tsrc.index(src)]
        for seed in (0, 1, 2):
            rel = f'{src}/seed{seed}/{TASK_DIR[task]}'
            mv = np.load(LE/'model_out'/src/f'seed{seed}'/f'{task}.npz')['velocity'].astype(np.float64).reshape(-1, 30)
            e2 = (((mv-ev)**2).sum(-1)-V)/30
            gate.append(abs(e2.mean()-lnt[rel]['velocity']['exc'])/lnt[rel]['velocity']['exc'])
            out['models'][(task, src, seed)] = dict(lam=lam, exc_norm=t**2*e2)
            c = np.load(G/'runs'/rel/'test_scale_curves.npz')
            R = c['common_response'][:256].astype(np.float64)
            eT = np.nanmean(np.abs(R-Tstar), axis=0)
            out['trace'][(task, src, seed)] = dict(eT=eT, R=R)
    out[('lam_grid')] = z['lam']
    print(task, 'done', flush=True)
out['gate_exc_max_rel'] = float(max(gate))
print('gate exc max rel diff', max(gate))
pickle.dump(out, open(Path(__file__).parent/'collect.pkl', 'wb'))
