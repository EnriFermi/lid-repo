"""Run-to-run spread of the old Gaussian model under the grid recipe (300 steps, CUDA graph, bf16, compile), seed 0,
twice: tells whether the old-vs-new training difference in smoke_gauss_check.json exceeds the compiled-kernel noise."""
import json
from types import SimpleNamespace

import numpy as np

import common as C
import train as TR


def main():
    data = C.datasets('cuda')
    recipe = json.loads((C.HERE/'recipe_grid_v2.json').read_text())
    arch = json.loads(recipe['train']['arch']); arch['precond'] = 'pixel'
    L, W = [], []
    for tag in ('old_a', 'old_b'):
        a = SimpleNamespace(**{**TR.DEFAULTS, **recipe['train'], 'arch': json.dumps(arch), 'name': tag,
                               'out': str(C.HERE/'logs/smoke_gauss'), 'seed': 0, 'beta': '2', 'nu': 'inf',
                               'graph': True, 'log_every': 100, 'steps': 300, 'eval': False, 'probes': 16})
        model, info, _ = TR.train(a, data=data, log=lambda *x: None)
        L.append(np.load(C.HERE/f'logs/smoke_gauss/{tag}/losses.npy'))
        W.append({k: v.detach().double().clone() for k, v in model.state_dict().items()})
    out = dict(loss_max_abs_diff=float(np.abs(L[0]-L[1]).max()),
               loss_max_rel_diff=float((np.abs(L[0]-L[1])/np.abs(L[0])).max()),
               ema_weight_max_abs_diff=max(float((W[0][k]-W[1][k]).abs().max()) for k in W[0]))
    print(json.dumps(out, indent=1))
    (C.HERE/'smoke_gauss_repeat.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
