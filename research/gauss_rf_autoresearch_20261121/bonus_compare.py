"""Bonus: the winning recipe on non-Gaussian source cells vs the grid models of the same cell (seed 0).

Test rows 0..255, 29 lambdas. Response T vs the exact trace of the cell's own noise law
(gent_grid_winner/trace_exact/<task>.npz, read-only; quadrature or Monte Carlo, see that folder). Full has no exact
reference for non-Gaussian kernels: reported are its mean curve and the fraction of negative Full values (the b8_ninf
spiral defect). Grid model curves: runs/b<beta>_n<nu>/seed0/<task>/test_scale_curves.npz rows 0..255.
Held-out loss guard (own source, 64 CRN draws) vs the grid model.
  python -B bonus_compare.py PACK BETA NU   -> results/bonus_<PACK>.json
"""
import json
import sys

import numpy as np
import torch

import common as C
import evalcurves as EV
from eval_test import load_model

TE = C.GRID/'trace_exact'


def main():
    pack, beta, nu = sys.argv[1:4]
    tag = f'b{beta}_n{nu}'
    rows = []
    for cell, name, s in C.TASKS:
        z = np.load(TE/f'{s}.npz')
        srcs = list(z['sources'])
        if tag not in srcs:
            continue
        Tex = z['T'][srcs.index(tag)]
        lam = z['lam']
        g = np.load(C.GRID/'runs'/tag/'seed0'/C.tag(cell)/'test_scale_curves.npz')
        gT, gF = g['common_response'][:256], g['common_prediction'][:256]
        mdir = next((C.HERE/'runs'/pack).glob(f'*__{s}__s0'))
        out = mdir/'test256.npz'
        model = load_model(mdir, cell)
        if out.is_file():
            q = np.load(out); F, T = q['F'], q['T']
        else:
            F, T = EV.curves(EV.with_model(cell, model), cell, C.load_test(cell)[:256], lam)
            np.savez_compressed(out, F=F.astype(np.float32), T=T.astype(np.float32))
        x = EV.holdout_normalized(cell)
        lv, ls = EV.heldout_losses(model, x, float(beta), float(nu))
        gm = EV.training.load_checkpoint(C.GRID/'runs'/tag/'seed0'/C.tag(cell)/'model.pt', device='cuda').model.eval()
        glv, gls = EV.heldout_losses(gm, x, float(beta), float(nu))
        ok = np.isfinite(Tex)
        lo = lam <= 1
        def err(A, m):
            e = np.abs(A-Tex); e = np.where(ok, e, np.nan)
            return float(np.nanmean(e[:, m]))
        allm = np.ones_like(lo)
        rows.append(dict(task=s, T_mae_new=err(T, allm), T_mae_grid=err(gT, allm), T_mae_new_lo=err(T, lo),
                         T_mae_grid_lo=err(gT, lo), T_mae_new_hi=err(T, ~lo), T_mae_grid_hi=err(gT, ~lo),
                         neg_full_frac_new=float((F < 0).mean()), neg_full_frac_grid=float((gF < 0).mean()),
                         min_meanF_new=float(F.mean(0).min()), min_meanF_grid=float(gF.mean(0).min()),
                         heldout_velocity_new=float(lv.mean()), heldout_velocity_grid=float(glv.mean()),
                         heldout_score_new=float(ls.mean()), heldout_score_grid=float(gls.mean())))
        print(json.dumps(rows[-1]), flush=True)
    C.write_json(C.HERE/f'results/bonus_{pack}.json', rows)


if __name__ == '__main__':
    main()
