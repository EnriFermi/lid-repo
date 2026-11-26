"""Cross-check of the Monte Carlo machinery of mc.py against deterministic quadrature for NON-Gaussian kernels.

Test law (not a benchmark task): X uniform on the square [-3, 3]^2 (d = 2, embedded in D = 30), 64 query points y
drawn uniformly in the square, the 29 protocol lambdas times the uniform task's scale.  Exact side: 2-D Gauss-Legendre
in (x1, x2) on [-3, 3]^2 intersected with y +- lam z_cut80, sinh-graded around y (quad2.graded), n = 384 vs 192 per
dimension.  MC side: the three estimators of mc.py with the restricted d = 2 kernel (same selection rules).
Reports, per source, the z-scores (MC - quadrature) / SE.

  python -B check_mc_square.py
"""
import json
import math
from pathlib import Path

import numpy as np
import torch

import kern
import mc
import quad2

HERE = Path(__file__).resolve().parent
dev = 'cuda'; f64 = torch.float64


def quad_square(y, lam, src, n):
    xg, wg = quad2.gl(n)
    B, L = len(y), len(lam)
    W = lam*quad2.zcut(src)
    wc = (lam*src.z_one).expand(B, L)
    offs, wts = [], []
    for i in range(2):
        lo = (y[:, i, None]-W[None]).clamp(-3, 3)-y[:, i, None]; hi = (y[:, i, None]+W[None]).clamp(-3, 3)-y[:, i, None]
        o, w = quad2.graded(lo, hi, wc, xg, wg); offs.append(o); wts.append(w)
    d1, d2_ = offs[0][..., :, None], offs[1][..., None, :]
    r2 = d1**2+d2_**2
    z2 = r2/lam[None, :, None, None]**2
    lw = torch.log((wts[0][..., :, None]*wts[1][..., None, :]).clamp_min(1e-300))+src.logf_z2(z2)
    w = torch.softmax(lw.flatten(-2), -1).view_as(lw)
    g = src.gamma_z2(z2)
    A = (w*r2*g).sum((-1, -2))
    m1, m2 = (w*d1).sum((-1, -2)), (w*d2_).sum((-1, -2))
    n1, n2 = (w*d1*g).sum((-1, -2)), (w*d2_*g).sum((-1, -2))
    return (A-m1*n1-m2*n2)/lam**2


def main():
    gen = torch.Generator(device=dev); gen.manual_seed(7)
    y = (torch.rand(64, 2, dtype=f64, device=dev, generator=gen)*2-1)*3
    lam = torch.as_tensor(kern.load_points('e2__e2_uniform_pca__coefficients')[2], dtype=f64, device=dev)
    N = 1_000_000
    Xu = (torch.rand(N, 2, dtype=f64, device=dev, generator=gen)*2-1)*3
    rep = {}
    for tag in ['b2_n2.5', 'b2_n5', 'b3_n3', 'b4_n10', 'b8_n2.5', 'b8_ninf', 'b2_ninf']:
        b, nu = tag[1:].split('_n'); src = kern.Source(b, nu)
        Tq = torch.cat([quad_square(y[i:i+2], lam, src, 384) for i in range(0, len(y), 2)])
        Tq2 = torch.cat([quad_square(y[i:i+2], lam, src, 192) for i in range(0, len(y), 2)])
        Z = src.sample_restricted(N, 2, dev, gen)
        z2 = (Z*Z).sum(1); g = src.gamma_z2(z2)
        V = torch.cat([(z2*g)[:, None], Z, Z*g[:, None]], 1)
        zs, rel, ses = [], [], []
        for p in range(len(y)):
            acc = mc.accept_mask('uniform', y[p], lam, Z).to(f64)
            n_acc = acc.sum(1); n_rej = N-n_acc
            Ts = torch.full((3, len(lam)), torch.nan, dtype=f64, device=dev); Ss = torch.full_like(Ts, torch.inf); Es = torch.zeros_like(Ts)
            for k, cv in ((0, False), (1, True)):
                Ts[k], Ss[k], Es[k] = mc.est_rejection(acc, V, 2, cv)
            Ts[2], Ss[2], Es[2] = mc.est_uniform_is(Xu, y[p], lam, src)
            ok = torch.isfinite(Ts) & torch.isfinite(Ss)
            ok[0] &= n_acc >= mc.MIN_ACCEPTED
            ok[1] &= ((n_rej == 0) | (n_rej >= mc.MIN_REJECTED_CV)) & (n_acc >= mc.MIN_ACCEPTED)
            ok[2] &= Es[2] >= mc.MIN_ESS_IS
            k = torch.where(ok, Ss, torch.full_like(Ss, torch.inf)).argmin(0)
            idx = torch.arange(len(lam), device=dev)
            T, S = Ts[k, idx], Ss[k, idx]
            d = (T-Tq[p]).cpu().numpy(); s = S.cpu().numpy()
            pos = s > 0
            zs += (d[pos]/s[pos]).tolist(); rel += (np.abs(d)/np.maximum(np.abs(Tq[p].cpu().numpy()), 1e-12)).tolist()
            ses += s[pos].tolist()
        zs = np.array(zs)
        rep[tag] = dict(quad_err_max=float((Tq-Tq2).abs().max()), n_cells=len(rel), rms_z=float(np.sqrt((zs**2).mean())),
                        frac_abs_z_gt3=float((np.abs(zs) > 3).mean()), max_abs_z=float(np.abs(zs).max()),
                        max_rel_diff=float(np.max(rel)), frac_rel_lt_1pct=float((np.array(rel) < 0.01).mean()))
        print(tag, json.dumps(rep[tag]), flush=True)
    (HERE/'check_mc_square.json').write_text(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
