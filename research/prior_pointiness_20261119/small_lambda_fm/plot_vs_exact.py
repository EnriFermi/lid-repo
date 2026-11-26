"""Median Full LID vs lambda against the exact posterior, spiral test points split into centre (r < 0.1) and tail."""
import importlib.util, sys
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = np.load('reference/exact_reference_small.npz'); lam = R['lam']; Fr = R['Fref']
spec = importlib.util.spec_from_file_location('ers', 'reference/exact_reference_small.py'); m = importlib.util.module_from_spec(spec)
sys.argv = ['x']; spec.loader.exec_module(m); C = 1/m.S0 < 0.1
runs = [('slfm_s0', 'new model, seed 0'), ('slfm_s1', 'new model, seed 1'), ('slfm_s2', 'new model, seed 2'),
        ('winner_lr3e-4_s0', 'winner LR 3e-4'), ('winner_lr1e-3_s0', 'winner LR 1e-3, seed 0')]
col = plt.cm.viridis(np.linspace(0, 0.85, len(runs)))
fig, ax = plt.subplots(2, 2, figsize=(13, 8.5), sharex=True)
for c, (reg, mk) in enumerate([('spiral centre, r < 0.1 (916 points)', C), ('tail, r > 0.1 (84 points)', ~C)]):
    for (n, lab), cl in zip(runs, col):
        F = np.load(f'curves/{n}.npz')['full'][mk]
        ls = '-' if n.startswith('slfm') else '--'
        ax[0, c].plot(lam, np.median(F, 0), ls, color=cl, label=lab, lw=1.6)
        ax[1, c].plot(lam, np.abs(F - Fr[mk]).mean(0), ls, color=cl, lw=1.6)
    ax[0, c].plot(lam, np.median(Fr[mk], 0), 'k:', lw=2.2, label='exact posterior')
    ax[0, c].axhline(1, color='gray', lw=0.6); ax[0, c].axvline(1e-5, color='gray', lw=0.6, ls='-.')
    ax[0, c].set_ylim(-0.5, 4); ax[0, c].set_title(reg); ax[0, c].set_ylabel('median Full LID over points')
    ax[1, c].set_yscale('log'); ax[1, c].set_ylabel('mean |Full − exact Full|'); ax[1, c].set_xlabel('λ (normalised units)')
    ax[1, c].axvline(1e-5, color='gray', lw=0.6, ls='-.')
    for a in ax[:, c]: a.set_xscale('log'); a.grid(alpha=0.3)
ax[0, 0].legend(fontsize=8)
fig.suptitle('Spiral: Full LID of the new model (λ ∈ [1e-5, 1], q = y + F, fresh points, 200k steps) and of the winner vs the exact posterior;\n'
             'dash-dot: lower end of the training λ range of the new model', fontsize=10)
fig.tight_layout(); fig.savefig('vs_exact.png', dpi=110)
