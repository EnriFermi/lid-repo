"""Selection-image evaluation of a trained model (no test images).

  * held-out loss per head on val[:2000] at the fixed t of common.LOSS_T and the uniform-t average;
  * Full / Response curves (29 protocol scales, Hutchinson with `probes` Rademacher probes) on the 1000 holdout
    images -> protocol lambda selection (argmin holdout Full MAE, ties -> smaller lambda; Response at the same index);
  * the same curves on val[:n_val] -> recipe-comparison MAE at the holdout-selected lambda, per k;
  * 512 samples (Heun, 100 steps): arrow-count distribution (connected components) vs real val images; 64 saved.
Writes <run>/eval.json, <run>/curves_sel.npz, <run>/samples.npy.

  python -B evaluate.py runs/<name>
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import common as C


def set_eval_precision():
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False


def per_k(pred, target):
    ks = sorted(set((target/6).astype(int).tolist()))
    return {int(k): float(np.abs(pred[target == 6*k]-6*k).mean()) for k in ks}


def evaluate(model, data, out, probes=16, n_val=1000, nsamp=512, log=print):
    out = Path(out); model.eval()
    model = model.float().to(memory_format=torch.contiguous_format)
    prev = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    set_eval_precision()
    res = {}
    t0 = time.time()
    res['heldout_loss'] = C.heldout_loss(model, data['val'])
    t1 = time.time()
    lam = C.protocol_scales()
    Fh, Rh = C.curves(model, data['holdout'], lam, probes)
    t2 = time.time()
    Fv, Rv = C.curves(model, data['val'][:n_val], lam, probes, seed=1)
    t3 = time.time()
    yh, yv = data['holdout_lid'], data['val_lid'][:n_val]
    k, mae_h = C.select(Fh, yh)
    kr, mae_hr = C.select(Rh, yh)
    res.update(scales=lam.tolist(), selected_index=k, selected_lambda=float(lam[k]),
               holdout_full_mae_curve=mae_h.tolist(),
               holdout_full_mae=float(mae_h[k]), holdout_response_mae_at_full_index=float(np.abs(Rh[:, k]-yh).mean()),
               val_full_mae=float(np.abs(Fv[:, k]-yv).mean()), val_response_mae=float(np.abs(Rv[:, k]-yv).mean()),
               val_full_mae_per_k=per_k(Fv[:, k], yv), val_response_mae_per_k=per_k(Rv[:, k], yv),
               val_full_mae_curve=np.abs(Fv-yv[:, None]).mean(0).tolist(),
               val_response_mae_curve=np.abs(Rv-yv[:, None]).mean(0).tolist(),
               response_selected_index=kr, response_selected_lambda=float(lam[kr]),
               val_response_mae_own_selection=float(np.abs(Rv[:, kr]-yv).mean()),
               val_mean_full_curve_per_k={int(kk): Fv[yv == 6*kk].mean(0).tolist() for kk in range(1, 5)},
               val_mean_response_curve_per_k={int(kk): Rv[yv == 6*kk].mean(0).tolist() for kk in range(1, 5)},
               probes=probes, n_holdout=len(yh), n_val=n_val)
    np.savez_compressed(out/'curves_sel.npz', scales=lam, holdout_full=Fh, holdout_response=Rh, holdout_target=yh,
                        val_full=Fv, val_response=Rv, val_target=yv)
    # samples
    smp = torch.cat([C.sample(model, 256, steps=100, seed=s) for s in range(nsamp//256)])
    t4 = time.time()
    raw = C.to_raw(smp)
    np.save(out/'samples.npy', np.clip(raw[:64], 0, 255).astype(np.uint8))
    cnt = C.count_arrows(raw); cnt_real = C.count_arrows(data['val_raw'][:nsamp].astype(np.float32))
    hist = lambda c: np.bincount(np.clip(c, 0, 8), minlength=9).tolist()
    # pixel-value check: fraction of pixels in the "edge" band (max channel 20..90) and saturation
    def pix(r):
        m = np.clip(r, 0, 255).max(-1)
        return dict(dark=float((m < 20).mean()), mid=float(((m >= 20) & (m < 90)).mean()), bright=float((m >= 90).mean()))
    res['samples'] = dict(count_hist_gen=hist(cnt), count_hist_real=hist(cnt_real),
                          count_l1=float(np.abs(np.array(hist(cnt))/len(cnt)-np.array(hist(cnt_real))/len(cnt_real)).sum()),
                          mean_count_gen=float(cnt.mean()), mean_count_real=float(cnt_real.mean()),
                          pixels_gen=pix(raw), pixels_real=pix(data['val_raw'][:nsamp].astype(np.float32)),
                          raw_range=[float(raw.min()), float(raw.max())])
    res['eval_seconds'] = dict(loss=t1-t0, holdout_curves=t2-t1, val_curves=t3-t2, samples=t4-t3,
                               jvp_rows_per_s=(len(yh)*len(lam)*probes)/(t2-t1))
    (out/'eval.json').write_text(json.dumps(res, indent=1))
    log(f"{out.name}: lambda* {res['selected_lambda']:.3g}  holdout Full MAE {res['holdout_full_mae']:.3f}  "
        f"val Full {res['val_full_mae']:.3f} Resp {res['val_response_mae']:.3f}  per-k {res['val_full_mae_per_k']}  "
        f"loss v/s {res['heldout_loss']['v_uniform']:.5f}/{res['heldout_loss']['s_uniform']:.5f}  "
        f"count L1 {res['samples']['count_l1']:.3f}  eval {res['eval_seconds']}")
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = prev
    return res


def main():
    p = argparse.ArgumentParser(); p.add_argument('run', type=Path); p.add_argument('--probes', type=int, default=16)
    p.add_argument('--weights', default='ema')
    a = p.parse_args()
    ck = torch.load(a.run/'model.pt', map_location='cuda')
    model = C.build(ck['arch']).cuda(); model.load_state_dict(ck[a.weights])
    evaluate(model, C.datasets(), a.run, probes=a.probes)


if __name__ == '__main__':
    main()
