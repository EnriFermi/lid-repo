"""Baseline under the fixed metric: the 5 canonical pilot checkpoints (protocol-selected weights and final raw
weights) and an empirical-Bayes reference (posterior over the 99k fit points; not a model, a rough floor).

Writes results/baseline_eval.json and results/losses_<name>_<split>.npz ((K, n) per-sample losses on the fixed draws).

  cd /home/coder/project/lid-repo && PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=0 \
    .venv/bin/python -B paper/notes/spiral_autoresearch_20261120/baseline_eval.py
"""
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from models import training  # noqa: E402

OUT = common.HERE/'results'; OUT.mkdir(exist_ok=True)


def breakdown(ls, t):
    edges = [0.001, 0.01, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 0.9, 0.99, 1.0]
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (t >= a) & (t < b) if b < 1 else (t >= a)
        rows.append(dict(t_lo=a, t_hi=b, mass=float(m.mean()), mean=float(ls[m].mean()),
                         contribution=float(ls[m].sum()/ls.size)))
    return rows


@torch.no_grad()
def empirical_bayes_fn(fit_plane):
    """v*(x_t, t) = (E[x | x_t] - x_t)/(1 - t) with the posterior over the fit points (plane coords only; the
    28 null coordinates are exactly 0 in the data, so they do not change the weights)."""
    F = torch.as_tensor(fit_plane, dtype=torch.float64, device='cuda')
    F2 = (F*F).sum(1)

    def fn(xt, cond):
        t = (cond/999).double(); xt = xt.double()
        out = torch.empty_like(xt)
        for a in range(0, len(xt), 2048):
            y, tt = xt[a:a+2048, :2], t[a:a+2048]
            s = (1 - tt).clamp_min(1e-12)
            # log w_i = -||y - t x_i||^2 / (2 s^2)
            d2 = (y*y).sum(1, keepdim=True) - 2*tt[:, None]*(y @ F.T) + tt[:, None]**2*F2[None]
            w = torch.softmax(-d2/(2*s[:, None]**2), 1)
            ex = torch.zeros_like(xt[a:a+2048]); ex[:, :2] = w @ F
            out[a:a+2048] = (ex - xt[a:a+2048])/s[:, None]
        return out.float()
    return fn


def main():
    c = common.load_cell(load_test=True)
    res = {}
    for split in ('holdout', 'test'):
        x = c[split]
        rows = {}
        fn = empirical_bayes_fn(c['fit'][:, :2])
        m, ls, t = common.evaluate(fn, x)
        np.savez_compressed(OUT/f'losses_empirical_bayes_{split}.npz', ls=ls.astype(np.float32))
        rows['empirical_bayes'] = dict(mean=m, breakdown=breakdown(ls, t))
        for s in range(5):
            r = training.load_checkpoint(common.pilot_dir(s)/'model.pt', device='cuda')
            assert np.allclose(r.normalization_mean.double().numpy(), c['mean']) and float(r.normalization_scale) == c['scale']
            model = r.model.eval()
            for which in ('selected', 'final'):
                if which == 'final':
                    model.load_state_dict(r.final_model_state, strict=True)
                m, ls_m, _ = common.evaluate(lambda a, b: model(a, b), x)
                np.savez_compressed(OUT/f'losses_pilot_s{s}_{which}_{split}.npz', ls=ls_m.astype(np.float32))
                dmean, dse = common.paired(ls_m, ls)
                rows[f'pilot_s{s}_{which}'] = dict(mean=m, minus_empirical_bayes=dmean, se=dse,
                                                    best_step=r.best_epoch, breakdown=breakdown(ls_m, t))
                print(split, s, which, f'{m:.5f}', f'(EB {rows["empirical_bayes"]["mean"]:.5f})', flush=True)
        res[split] = rows
    json.dump(res, open(OUT/'baseline_eval.json', 'w'), indent=1)
    for split in res:
        for which in ('selected', 'final'):
            v = [res[split][f'pilot_s{s}_{which}']['mean'] for s in range(5)]
            print(f'{split} {which}: mean {np.mean(v):.5f} sd {np.std(v, ddof=1):.5f}  values {np.round(v, 5)}')
        print(f'{split} empirical Bayes: {res[split]["empirical_bayes"]["mean"]:.5f}')
        for b0, b1, b2 in zip(res[split]['empirical_bayes']['breakdown'], res[split]['pilot_s0_selected']['breakdown'],
                              res[split]['pilot_s0_final']['breakdown']):
            print(f'  t [{b0["t_lo"]:.3f},{b0["t_hi"]:.3f}) mass {b0["mass"]:.3f}  EB mean {b0["mean"]:.4f}  '
                  f's0 sel {b1["mean"]:.4f}  s0 final {b2["mean"]:.4f}   contrib EB {b0["contribution"]:.4f} s0 {b1["contribution"]:.4f}')


if __name__ == '__main__':
    main()
