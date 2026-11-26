"""Gate G5 evaluation of one trained model on selection images (test split stays closed).

For a run trained on cell (beta, nu):
  * held-out loss per head on val[:2000] at the 9 loss times and t ~ U[0.001, 1], noise of the cell (common.heldout_loss);
  * Full and Response curves at the 29 protocol scales on the 1000 holdout images (lambda selection: argmin holdout MAE
    of Full, ties -> smaller lambda) and on val[:1000] (reported), 16 Rademacher probes;
  * 512 samples by Heun (100 steps) from Y_0 = Z ~ the cell's noise law (common.sample draws Gaussian Z, which is wrong
    for non-Gaussian cells), arrow-count histogram vs 512 real val images, 64 saved.
Writes <run>/g5_eval.json, <run>/g5_curves.npz, <run>/g5_samples.npy.

  python -u -B g5_eval.py <run_dir> <beta> <nu>
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import common as C
import model_gp as MG
from test_posterior import safe_gent_noise


@torch.no_grad()
def sample_src(model, n, beta, nu, steps=100, seed=0):
    g = torch.Generator(device='cuda'); g.manual_seed(seed)
    b_, n_ = (float('inf') if beta == 'inf' else float(beta)), (float('inf') if nu == 'inf' else float(nu))
    z = torch.randn((n, 3072), device='cuda', generator=g)
    y = safe_gent_noise(z, b_, n_, g).view(n, 3, 32, 32)
    ts = torch.linspace(0., 1., steps+1, device='cuda')
    for i in range(steps):
        t0, t1 = ts[i].clamp(min=C.TIME_MIN), ts[i+1]
        h = float(t1-ts[i])
        v0 = model.v(y, t0.expand(n))
        if i < steps-1:
            v1 = model.v(y+h*v0, t1.expand(n))
            y = y+h*0.5*(v0+v1)
        else:
            y = y+h*v0
    return y


def per_k(pred, target):
    return {int(k): float(np.abs(pred[target == 6*k]-6*k).mean()) for k in range(1, 5)}


def main():
    run, beta, nu = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    ball = beta == 'inf'
    ck = torch.load(run/'model.pt', map_location='cuda')
    model = MG.build(ck['arch']).cuda(); model.load_state_dict(ck['ema']); model.eval()
    model = model.float().to(memory_format=torch.contiguous_format)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    data = C.datasets('cuda')
    t0 = time.time()
    res = dict(run=str(run), cell=f'b{beta}_n{nu}', arch=ck['arch'])
    res['heldout_loss'] = C.heldout_loss(model, data['val'], ball=ball, beta=beta, nu=nu)
    lam = C.protocol_scales()
    if ball:
        Rh = C.curves_response(model, data['holdout'], lam, 16); Fh = None
        Rv = C.curves_response(model, data['val'][:1000], lam, 16, seed=1); Fv = None
    else:
        Fh, Rh = C.curves(model, data['holdout'], lam, 16)
        Fv, Rv = C.curves(model, data['val'][:1000], lam, 16, seed=1)
    yh, yv = data['holdout_lid'], data['val_lid'][:1000]
    k, mae_h = C.select(Rh if ball else Fh, yh)
    res.update(scales=lam.tolist(), selected_index=k, selected_lambda=float(lam[k]), holdout_primary_mae_curve=mae_h.tolist(),
               val_response_mae=float(np.abs(Rv[:, k]-yv).mean()), val_response_mae_per_k=per_k(Rv[:, k], yv),
               val_response_mae_curve=np.abs(Rv-yv[:, None]).mean(0).tolist(),
               val_mean_response_curve_per_k={kk: Rv[yv == 6*kk].mean(0).tolist() for kk in range(1, 5)})
    if not ball:
        res.update(val_full_mae=float(np.abs(Fv[:, k]-yv).mean()), val_full_mae_per_k=per_k(Fv[:, k], yv),
                   val_full_mae_curve=np.abs(Fv-yv[:, None]).mean(0).tolist(),
                   val_mean_full_curve_per_k={kk: Fv[yv == 6*kk].mean(0).tolist() for kk in range(1, 5)})
    arrays = dict(scales=lam, holdout_response=Rh, val_response=Rv, holdout_target=yh, val_target=yv)
    if not ball:
        arrays.update(holdout_full=Fh, val_full=Fv)
    np.savez_compressed(run/'g5_curves.npz', **arrays)
    smp = torch.cat([sample_src(model, 256, beta, nu, seed=s) for s in range(2)])
    raw = C.to_raw(smp)
    np.save(run/'g5_samples.npy', np.clip(raw[:64], 0, 255).astype(np.uint8))
    cnt = C.count_arrows(raw); cnt_real = C.count_arrows(data['val_raw'][:512].astype(np.float32))
    hist = lambda c: np.bincount(np.clip(c, 0, 8), minlength=9)  # noqa: E731
    hg, hr = hist(cnt), hist(cnt_real)
    res['samples'] = dict(count_hist_gen=hg.tolist(), count_hist_real=hr.tolist(), empty_frac=float(hg[0]/len(cnt)),
                          count_l1=float(np.abs(hg/len(cnt)-hr/len(cnt_real)).sum()), mean_count_gen=float(cnt.mean()),
                          mean_count_real=float(cnt_real.mean()), finite=bool(np.isfinite(raw).all()))
    res['eval_seconds'] = time.time()-t0
    (run/'g5_eval.json').write_text(json.dumps(res, indent=1))
    hl = res['heldout_loss']
    print(f"{run.name}: Lv {hl['v_uniform']:.4f} Ls {hl['s_uniform']:.4f} lam* {res['selected_lambda']:.3g} "
          f"val Resp MAE {res['val_response_mae']:.3f} Full {res.get('val_full_mae', float('nan')):.3f} "
          f"empty {res['samples']['empty_frac']:.3f} L1 {res['samples']['count_l1']:.3f} {res['eval_seconds']:.0f}s", flush=True)


if __name__ == '__main__':
    main()
