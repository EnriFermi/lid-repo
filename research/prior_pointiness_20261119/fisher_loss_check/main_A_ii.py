"""Interim main result: exc variant (ii) (per-cell measured exc, interpolated in 1/nu), weight (A) (point mass at the
Gaussian cell's median selected lambda*, rule full), bias by the collapse T*_K(x, lam) ~ T*_Gauss(x, lam s_d(K)).
c fitted globally: log e_T = log c + log(D sqrt(I exc)) over (task, cell, seed, protocol lambda_k <= 1).
"""
import json, pickle, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr, pearsonr

HERE = Path(__file__).resolve().parent
G = HERE.parent/'gent_grid_winner'
sys.path.insert(0, str(G)); sys.path.insert(0, str(HERE))
from at_selected_common import TASKS, D_TASK, NUS, selection_rows   # noqa
from kernel_consts import s2_d, fisher_I, D                       # noqa

C = pickle.load(open(HERE/'collect.pkl', 'rb'))
LAM = C['lam_grid']
lg = np.log(LAM)
edges = np.exp(np.concatenate([[lg[0]-(lg[1]-lg[0])/2], (lg[1:]+lg[:-1])/2, [lg[-1]+(lg[-1]-lg[-2])/2]]))
BETAS = ['2', '3', '4', '8']
nuf = lambda n: np.inf if n == 'inf' else float(n)
Ival = {(b, n): fisher_I(float(b), nuf(n)) for b in BETAS for n in NUS}

# ---- c fit
rows = []
for (task, src, seed), m in C['models'].items():
    b, n = src[1:].split('_n')
    eT = C['trace'][(task, src, seed)]['eT']
    for k in range(len(LAM)):
        if LAM[k] > 1:
            break
        ind = (m['lam'] >= edges[k]) & (m['lam'] < edges[k+1])
        if ind.sum() < 20:
            continue
        ex = m['exc_norm'][ind].mean()
        if ex <= 0 or not np.isfinite(eT[k]) or eT[k] <= 0:
            continue
        rows.append((task, b, n, seed, k, eT[k], D*np.sqrt(Ival[(b, n)]*ex), ind.sum()))
y = np.log([r[5] for r in rows]); x = np.log([r[6] for r in rows])
logc = float(np.mean(y-x)); resid = y-x-logc
slope, icpt = np.polyfit(x, y, 1)
cfit = dict(n=len(rows), c=float(np.exp(logc)), pearson_log=float(pearsonr(x, y)[0]), spearman=float(spearmanr(x, y)[0]),
            resid_sd_log=float(resid.std()), free_slope=float(slope), free_intercept=float(icpt))
# within-task correlation (removes the between-task level)
cfit['pearson_log_within_task'] = {t: float(pearsonr(x[[r[0] == t for r in rows]], y[[r[0] == t for r in rows]])[0]) for t, _ in TASKS}
print(json.dumps(cfit, indent=1), flush=True)
c = cfit['c']

# ---- measured best + lambda_A
sel = [r for rule, r in selection_rows() if rule == 'full']
meas = {}
lamA = {}
for task, _ in TASKS:
    lamA[task] = float(np.median([r['selected_lambda'] for r in sel if r['task'] == task and r['src'] == 'b2_ninf']))
at = json.loads((G/'at_selected_table.json').read_text())['models']
for r in at:
    if r['rule'] != 'full':
        continue
    meas.setdefault((r['task'], r['beta'], r['nu']), []).append(r['trace_m256'])
measm = {k: float(np.mean(v)) for k, v in meas.items()}

# ---- bias via collapse
TG = {t: np.load(G/'trace_exact'/f'{t}.npz')['Tref_gauss'] for t, _ in TASKS}
def bias2_collapse(task, lam_eff):
    Tg = TG[task]; d = D_TASK[task]
    out = []
    for le in np.atleast_1d(lam_eff):
        vals = []
        for i in range(Tg.shape[0]):
            ok = np.isfinite(Tg[i])
            if le < LAM[ok][0]:
                Tv = d+(Tg[i][ok][0]-d)*(le/LAM[ok][0])**2
            else:
                Tv = np.interp(np.log(le), lg[ok], Tg[i][ok])
            vals.append((Tv-d)**2)
        out.append(np.mean(vals))
    return np.array(out)

def exc_window(task, src, lamc, fac=2.4):
    v = []
    for seed in (0, 1, 2):
        m = C['models'][(task, src, seed)]
        ind = (m['lam'] >= lamc/fac) & (m['lam'] <= lamc*fac)
        v.append(m['exc_norm'][ind])
    v = np.concatenate(v)
    return float(v.mean()), int(len(v))

NU_FINE = np.concatenate([np.geomspace(2.5, 2000, 120), [np.inf]])
from functools import lru_cache
@lru_cache(None)
def sI_fine(bf, d):
    return (np.array([np.sqrt(s2_d(bf, nu, d)) for nu in NU_FINE]), np.array([fisher_I(bf, nu) for nu in NU_FINE]))
res = dict(cfit=cfit, lamA=lamA, tasks={})
for task, name in TASKS:
    d = D_TASK[task]; la = lamA[task]
    tr = dict(lamA=la, d=d)
    best = min([(measm[(task, b, n)], b, n) for b in BETAS for n in NUS])
    tr['measured_best'] = dict(beta=best[1], nu=best[2], mae=best[0])
    tr['measured_ball'] = measm.get((task, 'inf', 'inf'))
    for b in ['2', '8']:
        bf = float(b)
        exg = {n: exc_window(task, f'b{b}_n{n}', la) for n in NUS}
        xi_g = np.array([1/nuf(n) for n in NUS]); le_g = np.log([max(exg[n][0], 1e-12) for n in NUS])
        o = np.argsort(xi_g)
        s_f, I_f = sI_fine(bf, d)
        ex_f = np.exp(np.interp(1/NU_FINE, xi_g[o], le_g[o]))
        B2 = bias2_collapse(task, la*s_f)
        Mt = c**2*D**2*I_f*ex_f
        L = B2+Mt
        j = int(np.argmin(L))
        # grid values
        s_gr = np.array([np.sqrt(s2_d(bf, nuf(n), d)) for n in NUS])
        Lg = bias2_collapse(task, la*s_gr)+c**2*D**2*np.array([Ival[(b, n)] for n in NUS])*np.exp(le_g)
        mg = np.array([measm[(task, b, n)] for n in NUS])
        rho = float(spearmanr(Lg, mg)[0])
        tr[f'beta{b}'] = dict(nu_star=float(NU_FINE[j]), L_min=float(L[j]), bias2_at=float(B2[j]), model_at=float(Mt[j]),
                              L_grid=Lg.tolist(), meas_grid=mg.tolist(), spearman=rho,
                              exc_grid={n: exg[n] for n in NUS}, bias2_grid=bias2_collapse(task, la*s_gr).tolist(),
                              grid_best_pred=NUS[int(np.argmin(Lg))], grid_best_meas=NUS[int(np.argmin(mg))])
    res['tasks'][task] = tr
    print(f"{name:16s} lamA={la:.4f} meas best b{best[1]} n{best[2]} ({best[0]:.3f}) | "
          f"b2: nu*={tr['beta2']['nu_star']:.3g} grid-pred {tr['beta2']['grid_best_pred']} meas {tr['beta2']['grid_best_meas']} rho={tr['beta2']['spearman']:.2f} | "
          f"b8: nu*={tr['beta8']['nu_star']:.3g} grid-pred {tr['beta8']['grid_best_pred']} meas {tr['beta8']['grid_best_meas']} rho={tr['beta8']['spearman']:.2f}")
    for b in ['2', '8']:
        print('   b', b, 'Lgrid', np.round(tr[f'beta{b}']['L_grid'], 4), 'bias2', np.round(tr[f'beta{b}']['bias2_grid'], 4), 'meas', np.round(tr[f'beta{b}']['meas_grid'], 3))
json.dump(res, open(HERE/'results_interim_A_ii.json', 'w'), indent=1, default=float)
