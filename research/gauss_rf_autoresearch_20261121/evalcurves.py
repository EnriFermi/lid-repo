"""Model LID curves through the grid's measurement path, primary score, and the held-out loss guard.

Curves: experiments.global_campaign_v2._prediction_curve(models.training.predict_lid, result, query, lambdas,
model=fair_campaign.prediction_spec('rectified_flow', geo, config), seed=0, batch_size=128, readout=...) — the exact
call of fair_campaign.run (phase 2 'post' of run_pack.py), FP32 with TF32 off. 'result' is the grid's TrainingResult
of the task (its normalisation mean/scale = protocol normalisation) with the model swapped for the model under test.

Guard: held-out FM loss (velocity and score separately) on the 1000 protocol holdout points, 64 draws per point,
common random numbers: copy of gent_grid_winner/heldout_loss.losses (CUDA generators seeded 20261121 / 20261122).
"""
from __future__ import annotations

import dataclasses
import json
import time
from functools import lru_cache

import numpy as np
import torch

import common as C

C.code_path()
from models import training                                    # noqa: E402
from models.native_gent import kernel_score                    # noqa: E402
from experiments import fair_campaign as fc, global_campaign_v2 as v2   # noqa: E402
import sys                                                     # noqa: E402
if str(C.GRID) not in sys.path:
    sys.path.append(str(C.GRID))
from safe_noise import safe_gent_noise                         # noqa: E402  (read-only import)

DRAWS, CHUNK, SEED, RADIUS_SEED = 64, 16, 20261121, 20261122


@lru_cache(maxsize=None)
def base_result(cell):
    """The grid's b2_ninf seed-0 TrainingResult of this task (normalisation, config, model template)."""
    return training.load_checkpoint(C.baseline_run(cell, 0)/'model.pt', device='cuda')


@lru_cache(maxsize=None)
def selection_ref():
    z = np.load(C.HERE/'results/selection_reference.npz')
    return {k: z[k] for k in z.files}


def curves(result, cell, query, lam):
    """(Full, Response) curves (n, L) of a TrainingResult on raw queries, exactly as fair_campaign.run."""
    prev = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    try:
        cfg = result.model.training_config
        geo = dict(kind='vector', ambient_dim=30)
        spec = fc.prediction_spec('rectified_flow', fc_geometry(cell), cfg)
        out = []
        for readout in ('full', 'response'):
            out.append(v2._prediction_curve(training.predict_lid, result, query, np.asarray(lam), model=spec,
                                            seed=0, batch_size=128, readout=readout))
        return out[0], out[1]
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = prev


@lru_cache(maxsize=None)
def fc_geometry(cell):
    from experiments.fair_protocol import geometry
    from datasets.registry import load_split
    _, cells = fc.inventory()
    c = next(x for x in cells if x.key == cell)
    tr = load_split(C.DATA, fc.dataset_spec(c), 'train', representation=c.representation, mmap_mode='r')
    return geometry(c.dataset, c.representation, tr.feature_shape)


def with_model(cell, model):
    return dataclasses.replace(base_result(cell), model=model)


def selection_curves(cell, model):
    ref = selection_ref(); name = C.REFNAME[cell]
    F, T = curves(with_model(cell, model), cell, ref[f'{name}__x'], ref[f'{name}__lam'])
    return F, T


def selection_score(cell, F, T):
    ref = selection_ref(); name = C.REFNAME[cell]
    return C.score(T, F, ref[f'{name}__Tref'], ref[f'{name}__Fref'], ref[f'{name}__lam'])


@torch.no_grad()
def heldout_losses(model, x, beta=2., nu=float('inf')):
    """Copy of gent_grid_winner/heldout_loss.losses (score head always present here)."""
    prev = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    g = torch.Generator(device='cuda'); g.manual_seed(SEED)
    gr = torch.Generator(device='cuda'); gr.manual_seed(RADIUS_SEED)
    n, d = x.shape
    lv, ls = torch.zeros(n, device='cuda', dtype=torch.float64), torch.zeros(n, device='cuda', dtype=torch.float64)
    xx = x.repeat(CHUNK, 1)
    for _ in range(DRAWS//CHUNK):
        t = 0.001+0.999*torch.rand(CHUNK*n, device='cuda', generator=g)
        z = safe_gent_noise(torch.randn(CHUNK*n, d, device='cuda', generator=g), beta, nu, gr)
        y = t[:, None]*xx+(1-t[:, None])*z; c = 999*t
        lv += (model(y, c)-(xx-z)).square().mean(1).double().view(CHUNK, n).sum(0)
        ls += (model.kernel_score_output(y, c)-kernel_score(z, beta, nu)).square().mean(1).double().view(CHUNK, n).sum(0)
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = prev
    lv, ls = lv/DRAWS, ls/DRAWS
    return lv.cpu().numpy(), ls.cpu().numpy()


def holdout_normalized(cell):
    """The 1000 protocol holdout points, normalised with the protocol normalisation (as heldout_loss.py)."""
    res = base_result(cell)
    ids = np.load(C.baseline_run(cell, 0)/'holdout_curve.npz')['query_ids']
    from datasets.registry import load_split
    _, cells = fc.inventory()
    c = next(x for x in cells if x.key == cell)
    tr = load_split(C.DATA, fc.dataset_spec(c), 'train', representation=c.representation, mmap_mode='r')
    raw = torch.as_tensor(np.asarray(tr.features).reshape(len(tr.features), -1)[ids], dtype=torch.float32, device='cuda')
    mean = torch.as_tensor(np.asarray(res.normalization_mean), dtype=torch.float32, device='cuda').reshape(1, -1)
    return (raw-mean)/float(res.normalization_scale)
