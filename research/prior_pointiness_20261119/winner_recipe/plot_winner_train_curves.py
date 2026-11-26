"""Training curves of the spiral autoresearch runs (paper/notes/spiral_autoresearch_20261120/runs/*/train_losses.npy:
the training FM loss of every step = batch mean over the batch of the coordinate-mean squared error, fit points,
t ~ U[0.001, 1], z ~ N(0, I_30)). x = share of the run's steps (all runs had the same wall-clock budget, except the
canonical replica: 128k steps). (a) learning rate; (b) running mean of the training loss over windows of equal sample
count (8.2M samples: 2000 steps of batch 4096 = 32000 steps of batch 256); (c) largest batch loss in each 0.5% of
training (log scale). Legend: holdout loss of the evaluated weights on the 64 shared triples per point."""
import json, sys, argparse
from pathlib import Path
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
AR = Path('/home/coder/project/lid-repo/paper/notes/spiral_autoresearch_20261120')
sys.path.insert(0, str(AR)); sys.path.insert(0, '/home/coder/project/lid-repo')
import train as tr
HERE = Path(__file__).resolve().parent
runs = [('f_b4096_s0', 'winner LR 1e-3, seed 0'), ('f_b4096_s1', 'winner LR 1e-3, seed 1'), ('f_b4096_s2', 'winner LR 1e-3, seed 2'),
        ('f_b4096_lr3e-4_s0', 'same recipe, LR 3e-4'), ('f_b4096_fp32_s0', 'same recipe, FP32'), ('replica_canon_s0', 'canonical recipe (128k steps, batch 256)')]
col = list(plt.cm.viridis(np.linspace(0, .85, 5))) + ['0.45']
fig, ax = plt.subplots(1, 3, figsize=(19, 5.2))
for (n, lab), c in zip(runs, col):
    res = json.load(open(AR/f'runs/{n}/result.json')); a = argparse.Namespace(**res['args'])
    l = np.load(AR/f'runs/{n}/train_losses.npy').astype(np.float64); S = len(l); x = np.arange(1, S + 1)/S
    lab2 = f"{lab}: holdout {res['holdout_loss']:.5f}"
    ax[0].plot(x, tr.lr_table(a, S), color=c, lw=1.8, label=lab)
    w = 8_192_000//a.batch; m = np.convolve(l, np.ones(w)/w, 'valid')
    ax[1].plot(x[w - 1:][::max(1, S//4000)], m[::max(1, S//4000)], color=c, lw=1.5, label=lab2)
    b = S//200; mx = l[:b*200].reshape(200, b).max(1)
    ax[2].plot((np.arange(200) + .5)/200, mx, color=c, lw=1.3, label=lab)
    print(f"{n:20s} steps {S:7d} batch {a.batch:5d} | running-mean train loss at 25/50/75/100%: "
          + ' '.join(f'{m[min(len(m) - 1, int(q*len(m)))]:.4f}' for q in (.25, .5, .75, 1.0)) + f" | largest batch loss after 2% of steps {l[S//50:].max():.1f}")
ax[0].set_yscale('log'); ax[0].set_title('learning rate'); ax[0].set_ylabel('LR')
ax[1].set_ylim(0.255, 0.30); ax[1].set_title('training loss, moving average over 8.2M examples'); ax[1].set_ylabel('FM loss on training points')
ax[2].set_yscale('log'); ax[2].set_title('largest batch loss in each 0.5% of training'); ax[2].set_ylabel('batch loss')
for a_ in ax: a_.set_xlabel('fraction of training steps'); a_.grid(alpha=.3)
ax[1].axvline(.75, color='k', ls=':', lw=1); ax[1].text(.755, .297, 'EMA start\n(winner)', fontsize=8)
ax[1].legend(fontsize=7.5, loc='upper right'); ax[0].legend(fontsize=7.5, loc='lower left')
fig.tight_layout(); fig.savefig(HERE/'winner_train_curves.png', dpi=110)
