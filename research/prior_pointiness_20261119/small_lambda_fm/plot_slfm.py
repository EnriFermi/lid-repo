"""Plots for the small-lambda denoiser study (CPU only): training curves and mean/median LID readout curves.

  python -B plot_slfm.py train | curves
"""
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
SEEDS = (0, 1, 2)
VIR = plt.cm.viridis
DECADES = ['[1e-5,1e-4)', '[1e-4,1e-3)', '[1e-3,1e-2)', '[1e-2,1e-1)', '[1e-1,1]']


def running(v, w):
    c = np.cumsum(np.insert(v.astype(np.float64), 0, 0))
    return np.arange(w, len(v) + 1), (c[w:] - c[:-w])/w


def train_plot():
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    ls = {0: '-', 1: '--', 2: ':'}
    for s in SEEDS:
        z = np.load(HERE/'runs'/f'slfm_s{s}'/'train_log.npz')
        x, r = running(z['total'], 2000)
        ax[0].plot(x, r, color=VIR(0.15 + 0.35*s), lw=1.5, label=f'seed {s}')
        bs, bc = z['bin_sum'], z['bin_cnt']
        W = 2000
        cs, cc = np.cumsum(bs.astype(np.float64), 0), np.cumsum(bc.astype(np.float64), 0)  # float64: spikes ~1e7/step
        for k in range(5):
            m = (cs[W:, k] - cs[:-W, k])/np.maximum(cc[W:, k] - cc[:-W, k], 1)
            ax[1].plot(np.arange(W + 1, len(bs) + 1), m, color=VIR(k/4.4), ls=ls[s], lw=1.2,
                       label=f'λ in {DECADES[k]}' if s == 0 else None)
        u, us, nu = z['u'], z['u_steps'], z['nu_grid']
        lam = np.exp(np.log(1e-5) + nu*(0 - np.log(1e-5)))
        if s == 0:
            pick = np.unique(np.linspace(0, len(us) - 1, 6).round().astype(int))
            for j, i in enumerate(pick):
                ax[2].plot(lam, u[i], color=VIR(j/(len(pick) - 0.6)), lw=1.5, label=f'seed 0, step {us[i]}')
        else:
            ax[2].plot(lam, u[-1], color='k', ls=ls[s], lw=1.2, label=f'seed {s}, final')
    ax[0].set(yscale='symlog', xlabel='step', ylabel='mean(l/exp(u) + u), running mean over 2000 steps',
              title='total EDM2 loss')
    ax[0].legend(frameon=False)
    ax[1].set(yscale='log', xlabel='step', ylabel='mean l = ||q-x||²/(D λ²), running 2000 steps',
              title='training-form loss per λ decade (solid s0, dashed s1, dotted s2)')
    ax[1].axhline(1/30, color='0.5', lw=0.8, ls='-.'); ax[1].text(0, 1/30, ' d/D = 1/30', va='bottom', color='0.4')
    ax[1].legend(frameon=False, fontsize=8)
    ax[2].set(xscale='log', xlabel='λ (normalized units)', ylabel='u(ln λ)', title='learned log-uncertainty u')
    ax[2].legend(frameon=False, fontsize=8)
    for a in ax:
        a.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(HERE/'training_curves.png', dpi=130)
    print(HERE/'training_curves.png')


def curves_plot():
    C = HERE/'curves'
    models = [(f'slfm_s{s}', f'new, seed {s}', VIR(0.1), ['-', '--', ':'][s]) for s in SEEDS]
    models += [('winner_lr3e-4_s0', 'winner LR 3e-4, seed 0', VIR(0.5), '-')]
    models += [(f'winner_lr1e-3_s{s}', f'winner LR 1e-3, seed {s}', VIR(0.82), ['-', '--', ':'][s]) for s in SEEDS]
    fig, ax = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    for name, lab, col, st in models:
        p = C/f'{name}.npz'
        if not p.exists():
            continue
        z = np.load(p)
        lam = z['lam']
        for j, key in enumerate(('full', 'response')):
            ax[0, j].plot(lam, z[key].mean(0), color=col, ls=st, lw=1.6, marker='o', ms=3, label=lab)
            ax[1, j].plot(lam, np.median(z[key], 0), color=col, ls=st, lw=1.6, marker='o', ms=3, label=lab)
    for i, stat in enumerate(('mean', 'median')):
        for j, key in enumerate(('Full', 'Response')):
            a = ax[i, j]
            a.axhline(1, color='0.3', lw=1, ls='-.')
            a.axvline(1e-5, color='0.5', lw=0.8, ls=':')
            a.set(xscale='log', title=f'{stat} {key} over the 1000 test points', ylabel=f'{stat} {key}')
            a.set_yscale('symlog', linthresh=1)
            a.grid(alpha=0.25, which='both')
            if i == 1:
                a.set_xlabel('λ (normalized units)')
    ax[0, 0].text(3e-2, 1, ' d = 1', va='bottom', color='0.3')
    ax[0, 0].text(1.05e-5, 50, 'new models trained on λ ≥ 1e-5', rotation=90, va='top', fontsize=8, color='0.4')
    ax[0, 0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE/'mean_curves.png', dpi=130)
    print(HERE/'mean_curves.png')


if __name__ == '__main__':
    {'train': train_plot, 'curves': curves_plot}[sys.argv[1]]()
