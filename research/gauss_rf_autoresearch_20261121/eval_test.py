"""Final confirmation on the TEST split (first 256 test rows, where corrected references exist for every task).

For each listed pack: every member's model.pt (EMA at the last step) -> Full/Response test curves through the grid
measurement path (evalcurves.curves); scores vs references('test') of summarize.py. Baseline: the grid's own stored
test curves (runs/b2_ninf/seed*/<task>/test_scale_curves.npz, rows 0..255).
Also the secondary protocol MAE is NOT computed here (needs the full 1000-point test + holdout selection; see
protocol_mae.py).
  python -B eval_test.py PACK [PACK ...]   -> results/test_<PACK>.json, runs/<PACK>/<member>/test256.npz
"""
import copy
import json
import sys

import numpy as np
import torch

import common as C
import evalcurves as EV
import summarize as SM
from train_rf import Core


def load_model(mdir, cell):
    ck = torch.load(mdir/'model.pt', map_location='cuda', weights_only=False)
    model = copy.deepcopy(EV.base_result(cell).model)
    if not ck['canonical_arch']:
        model.core = Core(30, **ck['arch']).cuda()
        model.score_core = copy.deepcopy(model.core)
    model.load_state_dict(ck['ema'], strict=True)
    return model.eval()


def main():
    refs = SM.references('test')
    for pack in sys.argv[1:]:
        rows = []
        for rj in sorted((C.HERE/'runs'/pack).glob('*/result.json')):
            r = json.loads(rj.read_text())
            cell = C.KEY[r['task']]
            name = C.REFNAME[cell]
            out = rj.parent/'test256.npz'
            if out.is_file():
                z = np.load(out); F, T = z['F'], z['T']
            else:
                model = load_model(rj.parent, cell)
                x = C.load_test(cell)[:256]
                lam = refs[r['task']][2]
                F, T = EV.curves(EV.with_model(cell, model), cell, x, lam)
                np.savez_compressed(out, F=F.astype(np.float32), T=T.astype(np.float32))
            sc = SM.task_score(T, F, refs[r['task']])
            rows.append(dict(name=r['name'], variant=r['variant'], task=r['task'], seed=r['seed'], test=sc))
            print(json.dumps(rows[-1]), flush=True)
        C.write_json(C.HERE/f'results/test_{pack}.json', rows)


def baseline_test():
    refs = SM.references('test')
    out, arrays = [], {}
    for cell, name, s in C.TASKS:
        for seed in range(3):
            z = np.load(C.baseline_run(cell, seed)/'test_scale_curves.npz')
            T, F = z['common_response'][:256], z['common_prediction'][:256]
            arrays[f'{s}__s{seed}__T'] = T; arrays[f'{s}__s{seed}__F'] = F
            out.append(dict(task=s, seed=seed, test=SM.task_score(T, F, refs[s])))
    C.write_json(C.HERE/'results/test_baseline.json', out)
    np.savez_compressed(C.HERE/'results/baseline_test256.npz', **arrays)


if __name__ == '__main__':
    if sys.argv[1:] == ['baseline']:
        baseline_test()
    else:
        main()
