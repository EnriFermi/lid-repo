"""Secondary metric (report only): protocol Full / Response test MAE with lambda selected on the holdout.

For each member of the listed packs: Full curve on the 1000 protocol holdout points and Full/Response curves on the
1000 test points through the grid measurement path; selection = argmin over candidate lambdas of the holdout MAE of
Full against the known d (ties -> smallest lambda, protocol rule), test MAE of Full and of Response at that index
(protocol reuse_full_indices); candidates = all 29 lambdas, and lambda <= 1 (restricted_selection.py).
Baseline: the grid receipts (results_table.json / results_table_lam1.json values recomputed from stored curves).
  python -B protocol_mae.py PACK[@SEEDS] [...]   -> results/protocol_<PACK>.json
"""
import json
import sys

import numpy as np

import common as C
import evalcurves as EV
from eval_test import load_model


def select(h, target, lam, max_lam=None):
    mae_h = np.abs(h-target[:, None]).mean(0)
    cand = np.arange(len(lam)) if max_lam is None else np.flatnonzero(lam <= max_lam)
    best = mae_h[cand].min()
    return int(cand[np.flatnonzero(mae_h[cand] <= best+1e-12)[0]])


def metrics(hF, tF, tT, target_h, target_t, lam):
    out = {}
    for tag, ml in (('all', None), ('lam1', 1.0)):
        k = select(hF, target_h, lam, ml)
        out[tag] = dict(index=k, lam=float(lam[k]), full_mae=float(np.abs(tF[:, k]-target_t).mean()),
                        response_mae=float(np.abs(tT[:, k]-target_t).mean()))
    return out


def baseline():
    rows = []
    for cell, _, s in C.TASKS:
        for seed in range(3):
            d = C.baseline_run(cell, seed)
            h, sc, t = np.load(d/'holdout_curve.npz'), np.load(d/'test_scale_curves.npz'), np.load(d/'test_predictions.npz')
            m = metrics(h['prediction'].astype(np.float64), sc['common_prediction'], sc['common_response'],
                        h['target'].astype(np.float64), t['target'].astype(np.float64), sc['common_scales'])
            rows.append(dict(task=s, seed=seed, **m))
    C.write_json(C.HERE/'results/protocol_baseline.json', rows)


def main():
    for arg in sys.argv[1:]:
        pack, _, only = arg.partition('@')                 # PACK@0,1 -> only these seeds
        rows = []
        for rj in sorted((C.HERE/'runs'/pack).glob('*/result.json')):
            r = json.loads(rj.read_text())
            if only and str(r['seed']) not in only.split(','):
                continue
            cell = C.KEY[r['task']]
            d0 = C.baseline_run(cell, 0)
            h0 = np.load(d0/'holdout_curve.npz'); t0 = np.load(d0/'test_predictions.npz')
            lam = h0['scales']
            out = rj.parent/'protocol_curves.npz'
            if out.is_file():
                z = np.load(out); hF, tF, tT = z['hF'], z['tF'], z['tT']
            else:
                model = load_model(rj.parent, cell)
                res = EV.with_model(cell, model)
                tk = C.load_task(cell)
                assert np.array_equal(tk['holdout_ids'][:1000], h0['query_ids'])
                hF, _ = EV.curves(res, cell, tk['holdout'][:1000], lam)
                tF, tT = EV.curves(res, cell, C.load_test(cell), lam)
                np.savez_compressed(out, hF=hF.astype(np.float32), tF=tF.astype(np.float32), tT=tT.astype(np.float32))
            m = metrics(hF, tF, tT, h0['target'].astype(np.float64), t0['target'].astype(np.float64), lam)
            rows.append(dict(name=r['name'], variant=r['variant'], task=r['task'], seed=r['seed'], **m))
            print(json.dumps(rows[-1]), flush=True)
        C.write_json(C.HERE/f'results/protocol_{pack}.json', rows)


if __name__ == '__main__':
    if sys.argv[1:] == ['baseline']:
        baseline()
    else:
        main()
