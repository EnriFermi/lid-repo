"""Figures for the fisher-loss check (reads collect.pkl, results.json; re-run collect.py first if collect.pkl is missing).
fig_cfit.png  : per task, measured clean-point model error e_T(lambda_k) = mean_x |T_theta - T*| vs predicted D sqrt(I exc(lambda_k)),
                one dot per (cell, seed, lambda_k <= 1); color = lambda_k; line = slope-1 fit with the global c.
fig_optimum.png: per task and beta, L(nu)/min L and measured MAE(nu)/min MAE (MAE = mean over seeds of mean_x |T_theta(x, lam*) - d|),
                plus the two parts of L (bias^2 and model term) divided by min L."""
import json, pickle, sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent; G = HERE.parent/'gent_grid_winner'
sys.path.insert(0, str(G)); sys.path.insert(0, str(HERE))
from at_selected_common import TASKS, D_TASK, NUS  # noqa
from kernel_consts import fisher_I, D               # noqa
C = pickle.load(open(HERE/'collect.pkl', 'rb')); R = json.load(open(HERE/'results.json'))
LAM = C['lam_grid']; lg = np.log(LAM)
edges = np.exp(np.concatenate([[lg[0]-(lg[1]-lg[0])/2], (lg[1:]+lg[:-1])/2, [lg[-1]+(lg[-1]-lg[-2])/2]]))
nuf = lambda n: np.inf if n == 'inf' else float(n)
c = R['cfit']['c']
tasks = [t for t, _ in TASKS]
fig, ax = plt.subplots(2, 4, figsize=(22, 10)); ax = ax.ravel()
norm = matplotlib.colors.LogNorm(LAM[0], 1.0)
for j, task in enumerate(tasks):
    xs, ys, cs = [], [], []
    for (tk, src, seed), m in C['models'].items():
        if tk != task: continue
        b, n = src[1:].split('_n'); I = fisher_I(float(b), nuf(n)); eT = C['trace'][(tk, src, seed)]['eT']
        for k in range(len(LAM)):
            if LAM[k] > 1: break
            ind = (m['lam'] >= edges[k]) & (m['lam'] < edges[k+1])
            if ind.sum() < 20: continue
            ex = m['exc_norm'][ind].mean()
            if ex <= 0 or not np.isfinite(eT[k]) or eT[k] <= 0: continue
            xs.append(D*np.sqrt(I*ex)); ys.append(eT[k]); cs.append(LAM[k])
    a = ax[j]; sc = a.scatter(xs, ys, c=cs, cmap='viridis', norm=norm, s=10, alpha=.7)
    lo, hi = min(xs), max(xs); g = np.geomspace(lo, hi, 10); a.plot(g, c*g, 'k--', lw=1.5, label=f'prediction: e = c·D·√(I·exc), c = {c:.3f}')
    a.set_xscale('log'); a.set_yscale('log'); a.grid(alpha=.3)
    r = np.corrcoef(np.log(xs), np.log(ys))[0, 1]
    a.set_title(f'{task} (d={D_TASK[task]}): corr(log) = {r:.2f}, n = {len(xs)}', fontsize=12)
    a.set_xlabel('predicted  D·√(I(K)·exc(λ))'); a.set_ylabel('measured  mean_x |T_model − T*|  (clean points)')
ax[0].legend(fontsize=9, loc='upper left')
ax[7].axis('off'); cb = fig.colorbar(sc, ax=ax[7], fraction=.5); cb.set_label('λ', fontsize=12)
ax[7].text(0.02, 0.5, f"all tasks: corr(log) = {R['cfit']['pearson_log']:.3f}\nSpearman = {R['cfit']['spearman']:.3f}\nfree slope = {R['cfit']['free_slope']:.3f} (formula: 1)\nn = {R['cfit']['n']}\none dot = (β, ν) cell × seed × λ ≤ 1", transform=ax[7].transAxes, fontsize=13, va='center')
fig.suptitle('Does the Stein–Fisher term predict the model trace error at clean points?  If yes, dots lie along the dashed line.', fontsize=15)
fig.tight_layout(); fig.savefig(HERE/'fig_cfit.png', dpi=90); plt.close(fig)

fig, ax = plt.subplots(2, 7, figsize=(30, 9), sharex=True)
xp = np.arange(len(NUS))
for j, task in enumerate(tasks):
    for i, b in enumerate(['2', '8']):
        e = R['tasks'][task][f'beta{b}']; L = np.array(e['L_grid']); M = np.array(e['meas_grid']); B2 = np.array(e['bias2_grid'])
        a = ax[i, j]
        a.plot(xp, L/L.min(), '-o', color=plt.cm.viridis(0.15), lw=2.5, label='loss L(ν) / min')
        a.plot(xp, M/M.min(), '-s', color=plt.cm.viridis(0.75), lw=2.5, label='measured LID MAE(ν) / min')
        a.plot(xp, B2/L.min(), ':', color=plt.cm.viridis(0.15), lw=1.5, label='part of L: bias² / min L')
        a.plot(xp, (L-B2)/L.min(), '--', color=plt.cm.viridis(0.15), lw=1.5, label='part of L: c²D²I·exc / min L')
        a.plot(xp[np.argmin(L)], 1, 'o', ms=16, mfc='none', mec=plt.cm.viridis(0.15), mew=2.5)
        a.plot(xp[np.argmin(M)], 1, 's', ms=16, mfc='none', mec=plt.cm.viridis(0.75), mew=2.5)
        a.set_xticks(xp); a.set_xticklabels(NUS); a.grid(alpha=.3); a.set_ylim(0, max(3.5, 1.1))
        a.set_title(f'β={b}, {task} (d={D_TASK[task]})  Spearman {e["spearman"]:+.2f}', fontsize=12)
        if i == 1: a.set_xlabel('ν')
    ax[0, 0].set_ylabel('value / its minimum over ν', fontsize=12); ax[1, 0].set_ylabel('value / its minimum over ν', fontsize=12)
ax[0, 0].legend(fontsize=9, loc='upper right')
fig.suptitle('Predicted optimum (loss L, big circle) vs measured optimum (LID MAE at selected λ*, big square). λ in L = median λ* of the Gaussian cell; exc measured per cell. y cut at 3.5.', fontsize=15)
fig.tight_layout(); fig.savefig(HERE/'fig_optimum.png', dpi=80); plt.close(fig)
print('ok')
