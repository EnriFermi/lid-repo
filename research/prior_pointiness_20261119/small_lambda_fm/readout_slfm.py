"""FP64 LID readout on the 27-point small-lambda grid for the new small-lambda denoisers and the winner baselines,
plus the per-decade mean training-form loss l = ||q - x||^2 / (D lambda^2) on 200k fresh points with fixed draws.

  validate          : winner LR 3e-4 seed 0 through the generic readout vs stored protocol Full curve
  curves NAME ...   : NAME = slfm_s{k} (runs/<NAME>/model.pt) or winner run name (f_b4096_lr3e-4_s0, f_b4096_s{k})
  losses NAME ...   : per-decade mean l (common random numbers, same for all models)

  PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 python -B readout_slfm.py validate
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import slfm_common as sc  # noqa: E402

CURVES = sc.HERE/'curves'
CKPTS = CURVES/'checkpoints'
LOSS_SEED, LOSS_N = 20261121, 200_000


def qfn_for(name):
    if name.startswith('slfm'):
        return sc.q_new(sc.load_new_model(sc.HERE/'runs'/name/'model.pt'))
    return sc.q_winner(sc.load_winner_core(name))


def out_name(name):
    if name.startswith('slfm'):
        return name
    return {'f_b4096_lr3e-4_s0': 'winner_lr3e-4_s0', 'f_b4096_s0': 'winner_lr1e-3_s0',
            'f_b4096_s1': 'winner_lr1e-3_s1', 'f_b4096_s2': 'winner_lr1e-3_s2'}[name]


def curves(qfn, y, lams):
    R, Fu = [], []
    for lam in lams:
        r, f = sc.readout(qfn, y, float(lam))
        R.append(r.cpu().numpy()); Fu.append(f.cpu().numpy())
    return np.stack(R, 1), np.stack(Fu, 1)


def setup():
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    y_np, qids = sc.test_points()
    return torch.as_tensor(y_np, dtype=torch.float64, device='cuda'), qids


def validate():
    y, qids = setup()
    lams = sc.lambda_grid()
    with np.load(sc.WINNER_CURVES/'f_b4096_lr3e-4_s0.npz') as z:
        scales, stored = z['scales'], z['prediction']
    ov = np.nonzero(scales <= 1)[0]
    assert np.allclose(lams[-len(ov):], scales[ov], rtol=1e-12), (lams[-len(ov):], scales[ov])
    t0 = time.time()
    R, Fu = curves(qfn_for('f_b4096_lr3e-4_s0'), y, lams[-len(ov):])
    d = np.abs(Fu - stored[:, ov])
    rel = d/np.maximum(np.abs(stored[:, ov]), 1e-12)
    res = dict(max_abs_diff=float(d.max()), max_rel_diff=float(rel.max()), mean_abs_diff=float(d.mean()),
               max_abs_diff_per_lambda=d.max(0).tolist(), lambdas=lams[-len(ov):].tolist(),
               stored_full_mean_per_lambda=stored[:, ov].mean(0).tolist(), seconds=time.time() - t0)
    CURVES.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(CURVES/'validation_winner_lr3e-4_s0.json', 'w'), indent=1)
    print(json.dumps(res, indent=1), flush=True)


def run_curves(names):
    y, qids = setup()
    lams = sc.lambda_grid()
    CURVES.mkdir(parents=True, exist_ok=True)
    for name in names:
        t0 = time.time()
        R, Fu = curves(qfn_for(name), y, lams)
        assert np.isfinite(R).all() and np.isfinite(Fu).all(), name
        np.savez_compressed(CURVES/f'{out_name(name)}.npz', lam=lams, response=R, full=Fu, query_ids=qids)
        if name.startswith('slfm'):  # EMA weights at the last step (core + u-net), the evaluated weights
            CKPTS.mkdir(parents=True, exist_ok=True)
            ck = torch.load(sc.HERE/'runs'/name/'model.pt', map_location='cpu', weights_only=False)
            torch.save(dict(ema_state=ck['ema_state'], args=ck['args'], normalization=ck['normalization'],
                            parametrization=ck['parametrization']), CKPTS/f'{name}_ema.pt')
        print(f'{name} -> {out_name(name)}.npz  {time.time()-t0:.1f}s  mean Full at lam[0], lam[14], lam[-1]: '
              f'{Fu[:, 0].mean():.3f} {Fu[:, 14].mean():.3f} {Fu[:, -1].mean():.3f}', flush=True)


@torch.no_grad()
def run_losses(names):
    setup()
    g = torch.Generator(device='cuda').manual_seed(LOSS_SEED)
    sampler = sc.SpiralSampler('cuda')
    x = sampler.sample(LOSS_N, g)
    loglam = sc.LOG_MIN + (sc.LOG_MAX - sc.LOG_MIN)*torch.rand(LOSS_N, dtype=torch.float64, device='cuda',
                                                              generator=g)
    lam = loglam.exp()
    z = torch.randn(LOSS_N, sc.D, dtype=torch.float64, device='cuda', generator=g)
    y = x + lam[:, None]*z
    edges = np.log(sc.BIN_EDGES)
    b = np.clip(np.searchsorted(edges, loglam.cpu().numpy(), side='right') - 1, 0, 4)
    path = CURVES/'binned_loss.json'
    table = json.load(open(path)) if path.exists() else {}
    for name in names:
        qfn = qfn_for(name)
        ls = []
        for a in range(0, LOSS_N, 20000):
            # lam varies per row: evaluate row-wise lambda
            q = qfn(y[a:a+20000], lam[a:a+20000])
            ls.append(((q - x[a:a+20000])/lam[a:a+20000, None]).square().sum(1)/sc.D)
        l = torch.cat(ls).cpu().numpy()
        row = {f'[{sc.BIN_EDGES[k]:g},{sc.BIN_EDGES[k+1]:g})': float(l[b == k].mean()) for k in range(5)}
        row['all'] = float(l.mean())
        row['n_per_bin'] = [int((b == k).sum()) for k in range(5)]
        table[out_name(name)] = row
        print(out_name(name), json.dumps(row), flush=True)
    json.dump(table, open(path, 'w'), indent=1)


def main():
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['validate', 'curves', 'losses'])
    p.add_argument('names', nargs='*')
    a = p.parse_args()
    if a.mode == 'validate':
        validate()
    elif a.mode == 'curves':
        run_curves(a.names)
    else:
        run_losses(a.names)


if __name__ == '__main__':
    main()
