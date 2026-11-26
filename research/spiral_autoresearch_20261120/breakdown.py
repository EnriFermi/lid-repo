"""Where a run's loss differs from a reference: per t-bin mean loss and contribution of the paired difference
(contribution = sum over the bin of (l_run - l_ref) / (K n), so contributions add up to the total difference).
t of the fixed draws is regenerated on the CPU (common.eval_draws uses a CPU generator).

  .venv/bin/python -B paper/notes/spiral_autoresearch_20261120/breakdown.py <ref run or pilot_fin> <run> [<run> ...]
"""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

EDGES = [0.001, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99, 0.999, 1.0001]


def load(name, split='holdout'):
    if name == 'pilot_fin':
        return np.mean([np.load(common.HERE/'results'/f'losses_pilot_s{s}_final_{split}.npz')['ls'] for s in range(5)], 0)
    if name == 'eb':
        return np.load(common.HERE/'results'/f'losses_empirical_bayes_{split}.npz')['ls'].astype(np.float64)
    return np.load(common.HERE/'runs'/name/f'losses_{split}.npz')['ls'].astype(np.float64)


def main():
    split = 'holdout'
    ref = load(sys.argv[1], split)
    t, _ = common.eval_draws(ref.shape[1], 30, device='cpu')
    t = t.double().numpy()
    print('bins: ' + '  '.join(f'[{a:.3f},{b:.3f})' for a, b in zip(EDGES[:-1], EDGES[1:])))
    print(f'{"ref " + sys.argv[1]:28s} ' + ' '.join(f'{ref[(t >= a) & (t < b)].mean():8.4f}' for a, b in zip(EDGES[:-1], EDGES[1:])))
    for name in sys.argv[2:]:
        x = load(name, split)
        cells = []
        for a, b in zip(EDGES[:-1], EDGES[1:]):
            m = (t >= a) & (t < b)
            cells.append(f'{(x[m] - ref[m]).sum()/ref.size*1e4:+8.1f}')
        print(f'{name[:28]:28s} ' + ' '.join(cells) + f'   total {(x - ref).mean()*1e4:+.1f} (1e-4 units)')


if __name__ == '__main__':
    main()
