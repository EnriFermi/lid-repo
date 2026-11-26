"""Gate (b): T*_K(x, lam) vs T*_Gauss(x, lam s_d(K)) for every smooth source (beta 2, 3, 4, 8) and task, lam <= 1.
Random variables: x uniform on the 256 trace points (true LID d); lam = protocol grid points 0.0039..0.81 (13 values).
Per (task, source): bias^2 exact B_K(lam) = mean_x (T*_K - d)^2 vs collapse B_c(lam) = mean_x (T*_G(x, lam s_d) - d)^2,
and mean curves mean_x T*. Reported: max over lam <= 1 of |B_c - B_K| / max(B_K, 0.01) and max |mean T diff|.
T*_G at lam s_d off the grid: linear in log lam; below lam_0 = 0.0039: (T - d) scaled by (lam/lam_0)^2; above 999: last value.
"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
G = HERE.parent/'gent_grid_winner'
sys.path.insert(0, str(G)); sys.path.insert(0, str(HERE))
from at_selected_common import TASKS, D_TASK, NUS   # noqa
from kernel_consts import s2_d                     # noqa


def tg_at(Tg, lam_grid, le, d):
    """Tg (P, K) Gaussian exact; le (L,) effective lambdas -> (P, L)."""
    lg = np.log(lam_grid)
    out = np.empty((Tg.shape[0], len(le)))
    for i in range(Tg.shape[0]):
        ok = np.isfinite(Tg[i]); l0 = lam_grid[ok][0]
        v = np.interp(np.log(np.maximum(le, l0)), lg[ok], Tg[i][ok])
        small = le < l0
        v[small] = d+(Tg[i][ok][0]-d)*(le[small]/l0)**2
        out[i] = v
    return out


if __name__ == '__main__':
    res = {}
    for task, _ in TASKS:
        z = np.load(G/'trace_exact'/f'{task}.npz'); lam = z['lam']; d = D_TASK[task]
        srcs = [str(s) for s in z['sources']]; kk = lam <= 1
        for b in ['2', '3', '4', '8']:
            for n in NUS:
                T = z['T'][srcs.index(f'b{b}_n{n}')][:, kk]
                s = np.sqrt(s2_d(float(b), np.inf if n == 'inf' else float(n), d))
                Tc = tg_at(z['Tref_gauss'], lam, lam[kk]*s, d)
                BK = np.nanmean((T-d)**2, 0); Bc = np.nanmean((Tc-d)**2, 0)
                mK = np.nanmean(T, 0); mc = np.nanmean(Tc, 0)
                rel = np.abs(Bc-BK)/np.maximum(BK, 0.01)
                res[f'{task}/b{b}_n{n}'] = dict(s_d=float(s), max_rel_bias2=float(np.nanmax(rel)),
                                                 max_abs_meanT=float(np.nanmax(np.abs(mc-mK))),
                                                 BK=BK.tolist(), Bc=Bc.tolist())
    json.dump(res, open(HERE/'collapse_check.json', 'w'), indent=1)
    for b in ['2', '3', '4', '8']:
        print('beta', b)
        for task, _ in TASKS:
            print(f'  {task:10s}', ' '.join(f"{res[f'{task}/b{b}_n{n}']['max_rel_bias2']:6.2f}/{res[f'{task}/b{b}_n{n}']['max_abs_meanT']:5.2f}" for n in NUS))
