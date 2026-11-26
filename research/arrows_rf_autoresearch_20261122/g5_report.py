"""G5 summary: table (g5.json), samples figure (g5_samples.png), Response curves vs lambda and vs lambda*s_d (g5_response.png).

Models (seed 0, winner recipe, 27 400 steps, batch 512): runs_gp/b<beta>_n<nu>_<variant>, variant = pixel_gent (corrected
analytic part), none (no analytic part), pixel (current Gaussian part; grid_runs/b2_n2.5/seed0 for b2_n2.5).
Curves: mean Response over the val[:1000] images with k arrows (nominal LID 6k), 16 probes, 29 protocol scales.
s_d^2 = h(d)/h(D), h(j) = M(j+1)/(j M(j-1)), M(j) = int_0^inf r^j k(r) dr (scale-free radial profile of the cell, D = 3072),
d = 6k: coordinate variance of the kernel restricted to a d-dimensional subspace (as in gent_grid_winner/plot_curves_beta8.py).
"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import common as C

CELLS = [('2', '2.5'), ('8', 'inf')]           # b2_ninf and the 'none' controls were stopped for grid v2
VARIANTS = [('pixel_gent', 'corrected part', '-'), ('pixel', 'current Gaussian part', ':')]   # 'none' runs were stopped


def run_dir(b, n, v):
    if (b, n, v) == ('2', '2.5', 'pixel'):
        return C.HERE/'grid_runs/b2_n2.5/seed0'
    return C.HERE/f'runs_gp/b{b}_n{n}_{v}'


from grid_v2 import s_d  # noqa: E402  (closed form for the Student; quadrature with the full tail otherwise)


def main():
    rows = {}
    for b, n in CELLS:
        for v, _, _ in VARIANTS:
            p = run_dir(b, n, v)/'g5_eval.json'
            if p.exists():
                e = json.loads(p.read_text())
                tr = json.loads((p.parent/'train.json').read_text())
                hl = e['heldout_loss']
                rows[f'b{b}_n{n}/{v}'] = dict(
                    loss_t=hl['t'], loss_v=hl['v'], loss_s=hl['s'], loss_v_uniform=hl['v_uniform'],
                    loss_s_uniform=hl['s_uniform'], selected_lambda=e['selected_lambda'],
                    val_response_mae=e['val_response_mae'], val_response_mae_per_k=e['val_response_mae_per_k'],
                    val_full_mae=e.get('val_full_mae'), val_full_mae_per_k=e.get('val_full_mae_per_k'),
                    best_val_response_mae=float(min(e['val_response_mae_curve'])),
                    best_val_response_lambda=float(e['scales'][int(np.argmin(e['val_response_mae_curve']))]),
                    samples=e['samples'], train_seconds=tr['train_seconds'], steps_per_s=tr['steps_per_s'],
                    compile_seconds=tr.get('compile_seconds'))
    sd = {f'b{b}_n{n}': {k: s_d(b, n, 6*k) for k in range(1, 5)} for b, n in CELLS}
    (C.HERE/'g5.json').write_text(json.dumps(dict(rows=rows, s_d=sd), indent=1))
    for k_, r in rows.items():
        print(f"{k_:24s} Lv {r['loss_v_uniform']:.4f} Ls {r['loss_s_uniform']:.4f} lam* {r['selected_lambda']:.3g} "
              f"RespMAE {r['val_response_mae']:.2f} FullMAE {r['val_full_mae'] or float('nan'):.2f} "
              f"best Resp {r['best_val_response_mae']:.2f}@{r['best_val_response_lambda']:.3g} "
              f"empty {r['samples']['empty_frac']:.3f} L1 {r['samples']['count_l1']:.2f} {r['steps_per_s']:.1f} it/s")
    # Response curves
    cols = plt.cm.viridis(np.linspace(0, 0.85, 4))
    fig, axes = plt.subplots(2, len(CELLS), figsize=(5.4*len(CELLS), 9), squeeze=False)
    for j, (b, n) in enumerate(CELLS):
        for v, lab, ls in VARIANTS:
            p = run_dir(b, n, v)/'g5_eval.json'
            if not p.exists():
                continue
            e = json.loads(p.read_text()); lam = np.array(e['scales'])
            for k in range(1, 5):
                y = np.array(e['val_mean_response_curve_per_k'][str(k)])
                for i, x in enumerate((lam, lam*sd[f'b{b}_n{n}'][k])):
                    axes[i, j].plot(x, y, color=cols[k-1], ls=ls, lw=1.6,
                                    label=f'{lab}, k={k}' if j == 0 and i == 0 else None)
        for i in range(2):
            ax = axes[i, j]
            for k in range(1, 5):
                ax.axhline(6*k, color=cols[k-1], ls=(0, (1, 3)), lw=0.8)
            ax.set_xscale('log'); ax.set_yscale('symlog', linthresh=1); ax.set_ylim(-1000, 5000); ax.grid(alpha=0.25, lw=0.5)
            ax.set_title(f'b{b}_n{n}: mean Response vs ' + ('λ' if i == 0 else 'λ·s_d (s_d per k)'), fontsize=10)
            ax.set_xlabel('λ' if i == 0 else 'λ·s_d')
    axes[0, 0].legend(fontsize=6.5, ncol=1)
    fig.suptitle('G5: mean Response per k on 1000 val images (16 probes)\nsolid: corrected part, dotted: current Gaussian part; '
                 'thin dotted horizontals: 6k; y symlog (linear for |y| < 1)', fontsize=10)
    fig.tight_layout(); fig.savefig(C.HERE/'g5_response.png', dpi=120)
    # samples
    vraw, _ = C.load_split('val')
    from plot_samples import grid
    fig, axes = plt.subplots(len(CELLS), 3, figsize=(4.2*3, 4.5*len(CELLS)), squeeze=False)
    for j, (b, n) in enumerate(CELLS):
        axes[j, 0].imshow(grid(vraw[:64])); axes[j, 0].set_title('real val images', fontsize=9)
        for i, (v, lab, _) in enumerate(VARIANTS):
            ax = axes[j, i+1]
            p = run_dir(b, n, v)/'g5_samples.npy'
            if p.exists():
                e = json.loads((p.parent/'g5_eval.json').read_text())['samples']
                ax.imshow(grid(np.load(p)))
                ax.set_title(f'b{b}_n{n}, {lab}\nempty {100*e["empty_frac"]:.1f}%, count L1 {e["count_l1"]:.2f}', fontsize=9)
            else:
                ax.set_title(f'b{b}_n{n}, {lab}: not trained', fontsize=9)
        for ax in axes[j]:
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle('G5 samples (Heun, 100 steps, from the cell\'s own noise law)', fontsize=11)
    fig.tight_layout(); fig.savefig(C.HERE/'g5_samples.png', dpi=110)
    print(C.HERE/'g5_response.png'); print(C.HERE/'g5_samples.png')


if __name__ == '__main__':
    main()
