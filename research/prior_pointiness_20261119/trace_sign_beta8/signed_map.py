"""Test (a): signed small-lambda model error of the Jacobian trace on the whole beta x nu grid, per task.

Random variables: x = one of the 256 trace points (test rows 0..255; weight 1/256), lambda = one of the first 4 protocol
scales 0.0039, 0.0061, 0.0095, 0.0148 (weight 1/4).
  exact  T*(x, lambda) = gent_grid_winner/trace_exact/<task>.npz  T[source b<beta>_n<nu>, x, k]
  model  T_m(x, lambda) = gent_grid_winner/runs/b<beta>_n<nu>/seed<s>/<task>/test_scale_curves.npz common_response[x, k]
Per seed: e_s = mean over the 4 lambdas of  mean over the 256 points of (T_m - T*).  Cell value = mean over seeds 0..2;
also the number of seeds with e_s < 0.  Gate: the beta = 8 cells reproduce the coordinator's table (03:20 entry).

  python -B signed_map.py  -> signed_map.json, signed_map.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

GRID = Path(__file__).resolve().parents[1]/'gent_grid_winner'
HERE = Path(__file__).resolve().parent
TASKS = ['exp', 'crescent', 'gaussian4', 'sphere4', 'spiral', 'uniform', 'spaghetti']
TASK_DIR = {'spiral': 'e1__e1_spiral_pca__coefficients', 'uniform': 'e2__e2_uniform_pca__coefficients',
            'exp': 'e6__e6_exp_pca__coefficients', 'crescent': 'e7__e7_crescent_moon_radius3.0__coefficients',
            'gaussian4': 'e8__e8_gaussian4_pca__coefficients', 'spaghetti': 'e8__e8_spaghetti_pca__coefficients',
            'sphere4': 'e8__e8_sphere4_pca__coefficients'}
BETAS = ['2', '3', '4', '8']
NUS = ['2.5', '3', '5', '10', '30', 'inf']
NLAM = 4


def main():
    out = {}
    for task in TASKS:
        z = np.load(GRID/'trace_exact'/f'{task}.npz')
        srcs = [str(s) for s in z['sources']]
        lam = z['lam']
        cell = {}
        for b in BETAS:
            for n in NUS:
                src = f'b{b}_n{n}'
                T = z['T'][srcs.index(src)][:, :NLAM]
                es = []
                for s in range(3):
                    c = np.load(GRID/'runs'/src/f'seed{s}'/TASK_DIR[task]/'test_scale_curves.npz')
                    assert np.allclose(c['common_scales'], lam, rtol=1e-12)
                    R = c['common_response'][:256, :NLAM].astype(np.float64)
                    es.append(float(np.nanmean(np.nanmean(R-T, 0))))
                cell[src] = dict(seeds=es, mean=float(np.mean(es)), n_neg=int(sum(e < 0 for e in es)),
                                 exact_minus_d=float(np.nanmean(T)))
        out[task] = cell
    (HERE/'signed_map.json').write_text(json.dumps(out, indent=1))
    # gate against the coordinator's beta = 8 table (seed values rounded to 0.01)
    ref = dict(exp=('+0.43/+0.57/+0.40', '-0.52/-0.46/-0.21'), sphere4=('+1.08/+1.01/+1.18', '-0.45/-0.38/-0.63'))
    for task, (a, b) in ref.items():
        for src, txt in (('b8_n2.5', a), ('b8_ninf', b)):
            want = [float(v) for v in txt.split('/')]
            got = out[task][src]['seeds']
            assert np.allclose(got, want, atol=0.006), (task, src, got, want)
    fig, axs = plt.subplots(2, 4, figsize=(17, 7.6))
    vmax = 1.0
    for ax, task in zip(axs.flat, TASKS):
        M = np.array([[out[task][f'b{b}_n{n}']['mean'] for n in NUS] for b in BETAS])
        im = ax.imshow(M, cmap='viridis', vmin=-vmax, vmax=vmax, aspect='auto')
        for i, b in enumerate(BETAS):
            for k, n in enumerate(NUS):
                c = out[task][f'b{b}_n{n}']
                col = 'white' if M[i, k] < 0.2 else 'black'
                ax.text(k, i-0.1, f'{M[i, k]:+.2f}', ha='center', va='center', fontsize=9, color=col)
                ax.text(k, i+0.25, f'{c["n_neg"]}/3 neg', ha='center', va='center', fontsize=6.5, color=col)
        ax.set_xticks(range(len(NUS)), [('∞' if n == 'inf' else n) for n in NUS])
        ax.set_yticks(range(len(BETAS)), BETAS)
        ax.set_xlabel('ν'); ax.set_ylabel('β'); ax.set_title(task)
    axs.flat[-1].axis('off')
    fig.colorbar(im, ax=axs.flat[-1], fraction=0.5, label='mean over 256 points, 4 λ ≤ 0.015, 3 seeds of T_model − T*')
    fig.suptitle('Signed model error of the Jacobian trace at small λ (0.0039–0.015); value clipped to ±1 in colour')
    fig.tight_layout()
    fig.savefig(HERE/'signed_map.png', dpi=130)
    for task in TASKS:
        print(task)
        for b in BETAS:
            print('  b', b, ' '.join(f'{out[task][f"b{b}_n{n}"]["mean"]:+.2f}({out[task][f"b{b}_n{n}"]["n_neg"]})'
                                     for n in NUS))


if __name__ == '__main__':
    main()
