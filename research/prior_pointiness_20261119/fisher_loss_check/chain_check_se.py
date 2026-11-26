"""Standard error of the shell signed trace error S per (model, lambda bin): is S resolved above Monte-Carlo noise of the
16 x 256 stored draws?  Same definitions as chain_check.py; restricts the S-vs-clean correlations to resolved bins."""
import pickle, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; G = HERE.parent/'gent_grid_winner'; LE = G/'loss_exact'
sys.path.insert(0, str(G)); sys.path.insert(0, str(HERE))
from at_selected_common import TASKS, TASK_DIR, NUS  # noqa
C = pickle.load(open(HERE/'collect.pkl', 'rb')); LAM = C['lam_grid']; lg = np.log(LAM)
edges = np.exp(np.concatenate([[lg[0]-(lg[1]-lg[0])/2], (lg[1:]+lg[:-1])/2, [lg[-1]+(lg[-1]-lg[-2])/2]]))
out = []
for task, _ in TASKS:
    dr = np.load(LE/f'draws_{TASK_DIR[task]}.npz'); t = dr['t'].astype(np.float64).reshape(-1); lam = (1-t)/t
    for b in ['2', '3', '4', '8']:
        for n in NUS:
            src = f'b{b}_n{n}'; E = np.load(LE/'exact'/task/f'{src}.npz')
            vs = E['vstar'].reshape(-1, 30).astype(np.float64); ss = E['sstar'].reshape(-1, 30).astype(np.float64)
            for seed in (0, 1, 2):
                mv = np.load(LE/'model_out'/src/f'seed{seed}'/f'{task}.npz')['velocity'].astype(np.float64).reshape(-1, 30)
                p = (ss*((1-t)[:, None]*(mv-vs))/lam[:, None]).sum(1)
                tr = C['trace'][(task, src, seed)]; eT = tr['eT']
                for k in range(len(LAM)):
                    if LAM[k] > 1: break
                    ind = (lam >= edges[k]) & (lam < edges[k+1])
                    if ind.sum() < 20 or not np.isfinite(eT[k]): continue
                    out.append((task, k, ind.sum(), p[ind].mean(), p[ind].std()/np.sqrt(ind.sum()), eT[k]))
N = np.array([o[2] for o in out]); S = np.array([o[3] for o in out]); se = np.array([o[4] for o in out]); ea = np.array([o[5] for o in out])
z = np.abs(S)/se
print(f'bins {len(out)}; draws per bin median {np.median(N):.0f} [p10 {np.percentile(N,10):.0f}, p90 {np.percentile(N,90):.0f}]')
print(f'|S|/se median {np.median(z):.2f}; fraction |S| > 2 se: {np.mean(z > 2):.2f}; > 3 se: {np.mean(z > 3):.2f}')
for task, _ in TASKS:
    m = np.array([o[0] == task for o in out]); r = m & (z > 3)
    c = np.corrcoef(np.log(np.abs(S[r])), np.log(ea[r]))[0, 1] if r.sum() > 10 else np.nan
    print(f'{task:10s} resolved(>3se) {r.sum():4d}/{m.sum()}  median |S| {np.median(np.abs(S[m])):.3f}  median se {np.median(se[m]):.3f}  '
          f'median e_abs {np.median(ea[m]):.3f}  corr(log|S|, log e_abs | resolved) {c:+.2f}')
