"""Figure for test (b): off-span block T_off (exact 0) and span-block error T_span - T* per (beta, nu), per task.

Values from jac_blocks.json: mean over 3 seeds, the 256 trace points and the 4 smallest lambdas (0.0039-0.015).
  python -B plot_blocks.py -> blocks.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
BETAS = ['2', '3', '4', '8']
NUS = ['2.5', '3', '5', '10', '30', 'inf']
TASKS = ['gaussian4', 'crescent', 'exp', 'sphere4', 'spiral', 'uniform', 'spaghetti']


def main():
    D = json.loads((HERE/'jac_blocks.json').read_text())
    fig, axs = plt.subplots(2, len(TASKS), figsize=(3.0*len(TASKS), 6.4))
    for j, task in enumerate(TASKS):
        d = D[task]; k = 30-len(d['span'])
        for i, (f, name) in enumerate((('T_off', 'off-span block T_off'), ('span_err', 'span block − T*'))):
            M = np.array([[np.mean([np.mean([r[f] for r in d[f'b{b}_n{n}/seed{s}']['rows']]) for s in range(3)])
                           for n in NUS] for b in BETAS])
            ax = axs[i, j]
            ax.imshow(M, cmap='viridis', vmin=-0.6, vmax=0.6, aspect='auto')
            for a in range(len(BETAS)):
                for c in range(len(NUS)):
                    ax.text(c, a, f'{M[a, c]:+.2f}', ha='center', va='center', fontsize=7.5,
                            color='white' if M[a, c] < 0.1 else 'black')
            ax.set_xticks(range(len(NUS)), [('∞' if n == 'inf' else n) for n in NUS], fontsize=8)
            ax.set_yticks(range(len(BETAS)), BETAS, fontsize=8)
            if j == 0:
                ax.set_ylabel(f'{name}\nβ')
            if i == 0:
                ax.set_title(f'{task} (span {len(d["span"])}, off-span {k})', fontsize=9)
            else:
                ax.set_xlabel('ν')
    fig.suptitle('Model Jacobian trace at clean points split into span and off-span coordinates; mean over 3 seeds, '
                 '256 points, λ = 0.0039–0.015 (colour clipped to ±0.6)', fontsize=10)
    fig.tight_layout()
    fig.savefig(HERE/'blocks.png', dpi=130)


if __name__ == '__main__':
    main()
