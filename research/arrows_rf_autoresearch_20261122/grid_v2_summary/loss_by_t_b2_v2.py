"""Held-out loss vs t on the 29 protocol scales (t = 1/(1+lam)), grid v2, beta = 2, all nu, seed 0.
For each t: L_v = E_{x ~ val[:N], Z ~ K_cell}[ mean_pixels |v(Y_t, t) - (x - Z)|^2 ],  L_s = same for the score head vs psi(Z),
Y_t = t x + (1-t) Z, fixed noise (seed 20261122), Z drawn from the cell's noise law (safe_gent_noise, as in common.heldout_loss).
Two predictors: the trained model (EMA weights), and its analytic part alone (network term set to 0: v = m - (u-m)/lam, s = s_hat).
  python -B loss_by_t_b2_v2.py -> loss_by_t_b2_v2.json
"""
import json, math, sys, time
from pathlib import Path
import numpy as np
import torch
H = Path(__file__).resolve().parent; A = H.parent
sys.path.insert(0, str(A))
import common as C
import model_gp as MG
NUS = ['2.5', '3', '5', '10', '30', 'inf']; N = 500; CH = 250
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
data = C.datasets('cuda'); x = data['val'][:N]
lam = C.protocol_scales(); T = 1/(1+lam)
C.frozen_path()
from models.native_gent import kernel_score
sys.path.insert(0, str(C.REPO/'paper/notes/prior_pointiness_20261119/gent_grid_winner'))
from safe_noise import safe_gent_noise
out = dict(lam=lam.tolist(), t=T.tolist(), n_images=N, cells={})
for nu in NUS:
    t0 = time.time()
    ck = torch.load(A/f'grid_runs_v2/b2_n{nu}/seed0/model.pt', map_location='cuda')
    model = MG.build(ck['arch']).cuda(); model.load_state_dict(ck['ema']); model.eval(); model = model.float()
    g = torch.Generator(device='cpu'); g.manual_seed(20261122)
    gg = torch.Generator(device='cuda'); gg.manual_seed(20261122)
    z = torch.randn((N, *x.shape[1:]), generator=g).to('cuda')
    if nu == 'inf':
        nz, ps = z, z
    else:
        nz = safe_gent_noise(z.reshape(N, -1), 2.0, float(nu), gg); ps = kernel_score(nz, 2.0, float(nu)).reshape(z.shape); nz = nz.reshape(z.shape)
    r = dict(net_v=[], net_s=[], ana_v=[], ana_s=[])
    with torch.no_grad():
        for tv in T:
            acc = np.zeros(4)
            for a in range(0, N, CH):
                xb, zb, pb = x[a:a+CH], nz[a:a+CH], ps[a:a+CH]
                tb = torch.full((len(xb),), float(tv), device='cuda'); tt = tb[:, None, None, None]
                y = tt*xb+(1-tt)*zb
                p = model.v.parts(y, tb)
                v = model.v.combine(y, tb, p); s = model.s.combine(y, tb, p)
                u, lm, m, sh, gate, tau = p
                va = m-(u-m)/lm; sa = sh
                tv_, ts_ = xb-zb, pb
                for i, q in enumerate([(v-tv_), (s-ts_), (va-tv_), (sa-ts_)]):
                    acc[i] += float(q.square().mean((1, 2, 3)).double().sum())
            acc /= N
            for k, key in enumerate(['net_v', 'net_s', 'ana_v', 'ana_s']):
                r[key].append(acc[k])
    out['cells'][f'b2_n{nu}'] = r
    print(nu, f'{time.time()-t0:.0f}s', flush=True)
    del model; torch.cuda.empty_cache()
(H/'loss_by_t_b2_v2.json').write_text(json.dumps(out, indent=1))
