"""Where does the Stein-Fisher chain lose the clean-point trace error?  Per model (task, cell, seed) and protocol lambda bin
(lambda_k <= 1, >= 20 draws), from the stored per-draw data of gent_grid_winner/loss_exact (exact posterior per draw):
  delta = (1-t)(v_theta - v*)  (error of the posterior mean of X, normalised coordinates), lam = (1-t)/t, s* = E[psi(Z)|Y].
  S   = mean[s* . delta/lam]                    = exact shell-averaged signed trace error E_Y tr(J_theta - J)  (Stein, exact)
  CS  = sqrt(mean|s*|^2) sqrt(mean|delta/lam|^2) (Cauchy-Schwarz bound)
  JS  = sqrt(D I) sqrt(mean|delta/lam|^2)        (after Jensen: = D sqrt(I exc))
  clean: e_abs = mean_x |T_theta - T*|, e_sgn = mean_x (T_theta - T*) at the 256 clean test points, same lambda_k.
Links: Jensen factor mean|s*|^2/(D I); CS alignment cos = S/CS; substitution = S vs e_sgn and |S| vs e_abs."""
import pickle, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; G = HERE.parent/'gent_grid_winner'; LE = G/'loss_exact'
sys.path.insert(0, str(G)); sys.path.insert(0, str(HERE))
from at_selected_common import TASKS, TASK_DIR, NUS  # noqa
from kernel_consts import fisher_I, D               # noqa
C = pickle.load(open(HERE/'collect.pkl', 'rb'))
LAM = C['lam_grid']; lg = np.log(LAM)
edges = np.exp(np.concatenate([[lg[0]-(lg[1]-lg[0])/2], (lg[1:]+lg[:-1])/2, [lg[-1]+(lg[-1]-lg[-2])/2]]))
nuf = lambda n: np.inf if n == 'inf' else float(n)
rows = []
for task, _ in TASKS:
    dr = np.load(LE/f'draws_{TASK_DIR[task]}.npz'); t = dr['t'].astype(np.float64).reshape(-1); lam = (1-t)/t
    for b in ['2', '3', '4', '8']:
        for n in NUS:
            src = f'b{b}_n{n}'; E = np.load(LE/'exact'/task/f'{src}.npz')
            vs = E['vstar'].reshape(-1, 30).astype(np.float64); ss = E['sstar'].reshape(-1, 30).astype(np.float64)
            I = fisher_I(float(b), nuf(n))
            for seed in (0, 1, 2):
                mv = np.load(LE/'model_out'/src/f'seed{seed}'/f'{task}.npz')['velocity'].astype(np.float64).reshape(-1, 30)
                dl = ((1-t)[:, None]*(mv-vs))/lam[:, None]
                tr = C['trace'][(task, src, seed)]; R = tr['R']; eT = tr['eT']
                Tst = np.load(G/'trace_exact'/f'{task}.npz'); Tst = Tst['T'][[str(s) for s in Tst['sources']].index(src)]
                esg = np.nanmean(R-Tst, axis=0)
                for k in range(len(LAM)):
                    if LAM[k] > 1: break
                    ind = (lam >= edges[k]) & (lam < edges[k+1])
                    if ind.sum() < 20 or not np.isfinite(eT[k]): continue
                    S = np.mean((ss[ind]*dl[ind]).sum(1)); s2 = np.mean((ss[ind]**2).sum(1)); d2 = np.mean((dl[ind]**2).sum(1))
                    rows.append(dict(task=task, b=b, n=n, seed=seed, k=k, S=S, CS=np.sqrt(s2*d2), JS=np.sqrt(D*I*d2),
                                     jf=s2/(D*I), eabs=eT[k], esg=esg[k]))
pickle.dump(rows, open(HERE/'chain_rows.pkl', 'wb'))
def corr(a, b): a, b = np.asarray(a), np.asarray(b); return np.corrcoef(a, b)[0, 1]
print(f"n = {len(rows)}")
hdr = 'task        Jensen s2/(DI) med [p10,p90] | CS cos med|cos| [p10,p90] | corr(log|S|, log e_abs) | corr(S, e_sgn) | corr(log JS, log e_abs)'
print(hdr)
for task, _ in TASKS + [('ALL', None)]:
    r = [x for x in rows if task == 'ALL' or x['task'] == task]
    jf = np.array([x['jf'] for x in r]); cs = np.array([x['S']/x['CS'] for x in r])
    S = np.array([x['S'] for x in r]); ea = np.array([x['eabs'] for x in r]); es = np.array([x['esg'] for x in r]); JS = np.array([x['JS'] for x in r])
    print(f"{task:10s}  {np.median(jf):.2f} [{np.percentile(jf,10):.2f},{np.percentile(jf,90):.2f}]            | "
          f"{np.median(np.abs(cs)):.3f} [{np.percentile(np.abs(cs),10):.3f},{np.percentile(np.abs(cs),90):.3f}]     | "
          f"{corr(np.log(np.abs(S)+1e-12), np.log(ea)):+.2f}                    | {corr(S, es):+.2f}          | {corr(np.log(JS), np.log(ea)):+.2f}")
