"""One-time test evaluation (base and winner only), after the winner is frozen.

lambda = the holdout-selected scale in <run>/eval.json (protocol rule, frozen before this script reads test images).
  * all 10000 test images at that lambda, 64 Rademacher probes: Full and Response MAE vs 6k, per k, bootstrap CI;
  * the first 2000 test images at all 29 scales, 16 probes: mean Full / Response curves per k (curves_test.npz).
Writes <run>/test.json.

  python -u -B test_eval.py runs/base runs/<winner>
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import common as C


def per_k(pred, y):
    return {int(k): float(np.abs(pred[y == 6*k]-6*k).mean()) for k in range(1, 5)}


def boot(pred, y, n=2000, seed=0):
    r = np.random.default_rng(seed); e = np.abs(pred-y)
    m = [e[r.integers(0, len(e), len(e))].mean() for _ in range(n)]
    return [float(np.quantile(m, .025)), float(np.quantile(m, .975))]


def main():
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    traw, tlid = C.load_split('test')
    X = C.to_model(traw); y = tlid.astype(np.float64)
    lam = C.protocol_scales()
    for run in map(Path, sys.argv[1:]):
        ev = json.loads((run/'eval.json').read_text())
        k = ev['selected_index']
        ck = torch.load(run/'model.pt', map_location='cuda')
        model = C.build(ck['arch']).cuda(); model.load_state_dict(ck['ema']); model.eval()
        t0 = time.time()
        F, R = C.readout(model, X, lam[k], probes=64, seed=7)
        t1 = time.time()
        Fc, Rc = C.curves(model, X[:2000], lam, probes=16, seed=8)
        t2 = time.time()
        y2 = y[:2000]
        res = dict(selected_lambda=float(lam[k]), selected_index=k, n_test=len(y), probes=64,
                   full_mae=float(np.abs(F-y).mean()), full_mae_ci95=boot(F, y), full_mae_per_k=per_k(F, y),
                   response_mae=float(np.abs(R-y).mean()), response_mae_ci95=boot(R, y), response_mae_per_k=per_k(R, y),
                   full_mean_per_k={int(kk): float(F[y == 6*kk].mean()) for kk in range(1, 5)},
                   response_mean_per_k={int(kk): float(R[y == 6*kk].mean()) for kk in range(1, 5)},
                   curves_n=2000, curves_probes=16, scales=lam.tolist(),
                   curve_full_mae=np.abs(Fc-y2[:, None]).mean(0).tolist(),
                   curve_response_mae=np.abs(Rc-y2[:, None]).mean(0).tolist(),
                   curve_full_mean_per_k={int(kk): Fc[y2 == 6*kk].mean(0).tolist() for kk in range(1, 5)},
                   curve_response_mean_per_k={int(kk): Rc[y2 == 6*kk].mean(0).tolist() for kk in range(1, 5)},
                   seconds=dict(selected=t1-t0, curves=t2-t1))
        # September comparison rule (arrows_repair / arrows_fix_goal): half-octave grid 2^(j/2) on [1/256, 64], then
        # 1/32-octave refinement lambda_c * 2^(j/32), j = -16..16, on the 1000 holdout images (P16 here, P64 there);
        # test Full/Response at the refined lambda on all 10000 test images, 64 probes.
        d = C.datasets(); xh, yh = d['holdout'], d['holdout_lid']
        g1 = 2.**(np.arange(-16, 13)/2)
        Fh1, Rh1 = C.curves(model, xh, g1, probes=16, seed=11)
        k1, _ = C.select(Fh1, yh)
        g2 = np.clip(g1[k1]*2.**(np.arange(-16, 17)/32), 1/256, 64)
        Fh2, Rh2 = C.curves(model, xh, g2, probes=16, seed=12)
        k2, mae2 = C.select(Fh2, yh)
        Fr, Rr = C.readout(model, X, g2[k2], probes=64, seed=13)
        res['sept_rule'] = dict(coarse_lambda=float(g1[k1]), refined_lambda=float(g2[k2]), holdout_full_mae=float(mae2[k2]),
                                test_full_mae=float(np.abs(Fr-y).mean()), test_full_mae_ci95=boot(Fr, y),
                                test_full_mae_per_k=per_k(Fr, y), test_response_mae=float(np.abs(Rr-y).mean()),
                                test_response_mae_per_k=per_k(Rr, y))
        np.savez_compressed(run/'curves_test.npz', scales=lam, full=Fc, response=Rc, target=y2, full_sel=F, response_sel=R,
                            target_sel=y)
        (run/'test.json').write_text(json.dumps(res, indent=1))
        print(run.name, json.dumps({kk: res[kk] for kk in ('selected_lambda', 'full_mae', 'full_mae_ci95', 'full_mae_per_k',
                                                            'response_mae', 'response_mae_per_k', 'seconds', 'sept_rule')}),
              flush=True)
    energy_control(X, y)


def energy_control(X, y):
    """No-network control of arrows_repair: q = fit mean, Response = 0, Full = ||x||^2 / lambda^2 (normalized x);
    lambda = exact holdout-MAE minimizer (weighted median of ||x||^2/d over the 1000 holdout images)."""
    d = C.datasets(); xh, yh = d['holdout'], d['holdout_lid']
    eh = xh.double().square().sum((1, 2, 3)).cpu().numpy()
    # MAE(c) = mean |c e_i - d_i| with c = 1/lambda^2: minimizer = weighted median of d_i/e_i with weights e_i
    r = yh/eh; o = np.argsort(r); w = eh[o]/eh.sum(); c = r[o][np.searchsorted(np.cumsum(w), 0.5)]
    et = X.double().square().sum((1, 2, 3)).cpu().numpy()
    F = c*et
    out = dict(lambda_=float(1/np.sqrt(c)), test_full_mae=float(np.abs(F-y).mean()), test_full_mae_per_k=per_k(F, y),
               holdout_full_mae=float(np.abs(c*eh-yh).mean()))
    (C.HERE/'energy_control.json').write_text(json.dumps(out, indent=1))
    print('energy control', json.dumps(out), flush=True)


if __name__ == '__main__':
    main()
