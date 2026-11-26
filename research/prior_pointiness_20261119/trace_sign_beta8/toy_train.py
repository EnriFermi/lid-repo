"""Controlled CPU retraining: does the law of the noise radius alone set the sign of the clean-point normal block?

Data X: gaussian4 generator (raw: 1/4 each N(c_k, 9^-k I_5), c = (3,3), (-3,-3), (3,-3), (-3,3) in coords 0-1, coords
5..29 exactly 0), normalised with the grid checkpoint's scale 0.8042 (mean 0).  Noise Z = R U, U uniform on S^29, R from
the chosen law, unit coordinate variance (any radial kernel is fully described by the law of R).  Same backbone as the
grid (PointResidualCore width 512, condition 999 t), velocity target X - Z, unweighted coordinate-mean MSE.
Differences from the grid (all variants share them): t ~ U(T_MIN, 1) only (small lambda), batch 1024, STEPS steps,
AdamW peak 1e-3, warmup 300, cosine to 1%, clip 1.0, wd 1e-6, EMA 0.999 from 75% of the steps.
Variants: --law <src> (b8_ninf, b2_ninf, b8_n10, b2_n30, b8_n2.5, ...) and --heads 1 (velocity only) or 2 (plus the
kernel-score core with target psi(Z), one shared clip over both cores, as in the grid).  Laws of R can also be
'shell:<a>' = R/E-scale ~ exp(a N(0,1)) rescaled to unit coordinate variance (log-normal radius of log-sd a).
Clip statistics (runs after 2026-11-22 05:15 UTC): median total gradient norm before clipping, fraction of clipped steps.
Readout: at the 256 gaussian4 trace points, lambda = 0.0039, 0.0061, 0.0095, 0.0148: T_off = normal-block (coords 5..29)
trace of d q / d y (exact 0), T_span (exact = T*), and the ray profile m(r) = e . q(x + lambda r e) / lambda.

  python -B toy_train.py --law b8_ninf --seed 0 [--heads 1] [--steps 6000]  -> toy/<tag>.json
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as np
import torch

CODE = Path('/home/coder/project/lid-repo/worktrees/lid-gent-flow-20261120')
sys.path.insert(0, str(CODE))
from models.point_residual_field import PointResidualCore      # noqa: E402
from models.native_gent import kernel_score, unit_variance_scale  # noqa: E402
import jaclib as J                                                # noqa: E402

HERE = Path(__file__).resolve().parent
SCALE = 0.8042146563529968
CENT = torch.tensor([[3., 3.], [-3., -3.], [3., -3.], [-3., 3.]])
LAMS = [0.00390625, 0.00609390870677926, 0.00950674517159937, 0.014830908716631322]
RAY_R = np.array([0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 7, 8, 10])


def data(n, g):
    k = torch.randint(0, 4, (n,), generator=g)
    x = torch.zeros(n, 30)
    x[:, :5] = torch.randn(n, 5, generator=g)*(3.0**(-k.float()))[:, None]
    x[:, :2] += CENT[k]
    return x/SCALE


def radius(law, n, g):
    if law.startswith('shell:'):
        a = float(law.split(':')[1])
        r = torch.exp(a*torch.randn(n, generator=g, dtype=torch.float64))
        return r*math.sqrt(30/math.exp(2*a*a))             # E[R^2] = 30
    b, v = law[1:].split('_n'); b, v = float(b), float(v)
    g1 = torch._standard_gamma(torch.full((n,), 30/b, dtype=torch.float64), generator=g)
    if math.isinf(v):
        r = (b*g1)**(1/b)
    else:
        a2 = v/b
        g2 = torch._standard_gamma(torch.full((n,), a2+(1 if a2 < 1 else 0), dtype=torch.float64), generator=g)
        if a2 < 1:
            g2 = g2*torch.rand(n, generator=g, dtype=torch.float64).clamp_min(2.0**-60)**(1/a2)
        r = (v*g1/g2)**(1/b)
    return r*unit_variance_scale(30, b, v)


def noise(law, n, g):
    u = torch.randn(n, 30, generator=g, dtype=torch.float64)
    u = u/u.norm(dim=1, keepdim=True)
    return (u*radius(law, n, g)[:, None]).float()


class Net(torch.nn.Module):
    def __init__(self, heads):
        super().__init__()
        self.core = PointResidualCore(30, 512)
        self.score_core = PointResidualCore(30, 512) if heads == 2 else None

    def forward(self, x, c):
        return self.core(x, c)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--law', required=True); p.add_argument('--seed', type=int, default=0)
    p.add_argument('--heads', type=int, default=1); p.add_argument('--steps', type=int, default=6000)
    p.add_argument('--tmin', type=float, default=0.95); p.add_argument('--threads', type=int, default=6)
    p.add_argument('--batch', type=int, default=1024)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    tag = f'{a.law.replace(":", "")}_h{a.heads}_s{a.seed}_n{a.steps}_t{a.tmin}_b{a.batch}'
    out_f = HERE/'toy'/f'{tag}.json'
    out_f.parent.mkdir(exist_ok=True)
    torch.manual_seed(a.seed)
    g = torch.Generator().manual_seed(1000+a.seed)
    net = Net(a.heads)
    ema = [q.detach().clone() for q in net.core.parameters()]
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-6)
    W, S = 300, a.steps
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s+1)/W if s < W else
                                              0.01+0.99*0.5*(1+math.cos(math.pi*(s-W)/(S-W))))
    beta_nu = None if a.law.startswith('shell:') else tuple(float(v) for v in a.law[1:].split('_n'))
    t0 = time.time(); losses = []; gnorm = []
    for s in range(S):
        x = data(a.batch, g); z = noise(a.law, a.batch, g)
        t = a.tmin+(1-a.tmin)*torch.rand(a.batch, generator=g)
        u = t[:, None]*x+(1-t)[:, None]*z
        c = 999*t
        loss = (net.core(u, c)-(x-z)).square().mean()
        if a.heads == 2:
            loss = loss+(net.score_core(u, c)-kernel_score(z, *beta_nu)).square().mean()
        opt.zero_grad(); loss.backward()
        gnorm.append(float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)))
        opt.step(); sched.step()
        if s >= int(0.75*S):
            with torch.no_grad():
                for e, q in zip(ema, net.core.parameters()):
                    e.mul_(0.999).add_(q.detach(), alpha=0.001)
        else:
            with torch.no_grad():
                for e, q in zip(ema, net.core.parameters()):
                    e.copy_(q.detach())
        losses.append(float(loss))
    with torch.no_grad():
        for e, q in zip(ema, net.core.parameters()):
            q.copy_(e)
    net.eval()
    for q in net.parameters():
        q.requires_grad_(False)
    x = J.points('gaussian4')/SCALE
    rng = np.random.default_rng(7)
    E = rng.standard_normal((64, 25)); E /= np.linalg.norm(E, axis=1, keepdims=True)
    rows = []
    for lam in LAMS:
        Jq = J.jac_q(net, x, lam)
        dg = np.diagonal(Jq, axis1=1, axis2=2)
        e30 = np.zeros((64, 30)); e30[:, 5:] = E
        Y = (x[:64][None]+lam*RAY_R[:, None, None]*e30[None]).reshape(-1, 30)
        m = (J.q_val(net, Y, lam).reshape(len(RAY_R), 64, 30)*e30[None]).sum(-1).mean(1)/lam
        rows.append(dict(lam=lam, T_off=float(dg[:, 5:].sum(1).mean()), T_span=float(dg[:, :5].sum(1).mean()),
                         m_profile=m.tolist()))
    res = dict(law=a.law, heads=a.heads, seed=a.seed, steps=S, tmin=a.tmin, batch=a.batch,
               final_loss=float(np.mean(losses[-200:])), seconds=time.time()-t0, rows=rows, ray_r=RAY_R.tolist(),
               T_off_mean=float(np.mean([r['T_off'] for r in rows])),
               grad_norm_median=float(np.median(gnorm)), clipped_fraction=float(np.mean(np.array(gnorm) > 1.0)),
               clipped_fraction_last_quarter=float(np.mean(np.array(gnorm[int(0.75*S):]) > 1.0)))
    out_f.write_text(json.dumps(res, indent=1))
    print(tag, f'T_off={res["T_off_mean"]:+.3f}', [round(r['T_off'], 3) for r in rows], f'{res["seconds"]:.0f}s')


if __name__ == '__main__':
    main()
