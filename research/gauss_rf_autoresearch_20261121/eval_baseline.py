"""Baseline = the grid's Gaussian models (b2_ninf, seeds 0-2, 7 tasks, EMA at step 70 000 = runs/<rel>/model.pt).

For each model: selection-set curves (Full, Response) through the grid measurement path + primary score; held-out
loss guard (per point, 64 CRN draws); a reproduction check of the measurement path on the first 16 TEST points
against the grid's own test_scale_curves.npz (must be ~0); the test score from the grid's stored test curves
(only for the final confirmation table, not used for selection).
Writes results/baseline.json and results/baseline_curves.npz.
"""
import json
import time

import numpy as np
import torch

import common as C
import evalcurves as E


def main():
    ex = np.load(C.PILOT/'exact_reference.npz')
    rows, arrays = [], {}
    for seed in range(3):
        for cell, name, short in C.TASKS:
            t0 = time.time()
            run = C.baseline_run(cell, seed)
            res = E.training.load_checkpoint(run/'model.pt', device='cuda')
            res.model.eval()
            F, T = E.curves(res, cell, E.selection_ref()[f'{name}__x'], E.selection_ref()[f'{name}__lam'])
            sc = E.selection_score(cell, F, T)
            t_curve = time.time()-t0
            tc = np.load(run/'test_scale_curves.npz')
            if seed == 0:
                te = C.load_test(cell)[:16]
                F16, T16 = E.curves(res, cell, te, tc['common_scales'])
                repro = dict(full=float(np.abs(F16-tc['common_prediction'][:16]).max()),
                             response=float(np.abs(T16-tc['common_response'][:16]).max()))
            else:
                repro = None
            test_sc = C.score(tc['common_response'], tc['common_prediction'], ex[f'{name}__Tref'], ex[f'{name}__Fref'],
                              ex[f'{name}__lam'])
            x = E.holdout_normalized(cell)
            lv, ls = E.heldout_losses(res.model, x)
            rows.append(dict(seed=seed, task=short, sel=sc, test=test_sc, repro_test16=repro,
                             heldout_velocity=float(lv.mean()), heldout_score=float(ls.mean()),
                             curve_seconds=t_curve))
            arrays[f'{short}__s{seed}__F'] = F.astype(np.float32); arrays[f'{short}__s{seed}__T'] = T.astype(np.float32)
            arrays[f'{short}__s{seed}__lv'] = lv; arrays[f'{short}__s{seed}__ls'] = ls
            print(json.dumps(rows[-1]), flush=True)
    C.write_json(C.HERE/'results/baseline.json', rows)
    np.savez_compressed(C.HERE/'results/baseline_curves.npz', **arrays)


if __name__ == '__main__':
    main()
