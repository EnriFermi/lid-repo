"""Shared data loading and the fixed evaluation metric for the spiral FM-loss autoresearch (2026-11-20).

Data: cell e1/e1_spiral_pca/coefficients (D = 30). Fit/holdout partition = the protocol's
partition_source_train(seed 0); holdout = the 1000 query_ids stored in the seed-0 pilot holdout_curve.npz.
Normalization = the protocol normalization stored in the pilot checkpoints (mean vector + scalar scale;
identical for all pilot seeds, asserted in load_cell()).

Metric (identical for every candidate):
  L = E_{x ~ U(points), t ~ U[0.001, 1], z ~ N(0, I_D)} [ mean_d (v(x_t, 999 t) - (x - z))_d^2 ],
estimated with K = 64 draws (t, z) per point from ONE fixed generator (seed EVAL_SEED, common random numbers):
the same (t, z) for every candidate. Float32, TF32 off, model in eval mode.

Read-only use of the repo: run with python -B and PYTHONDONTWRITEBYTECODE=1.
"""
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path('/home/coder/project/lid-repo')
sys.path.insert(0, str(ROOT))
from experiments.fair_campaign import inventory, dataset_spec  # noqa: E402
from experiments import global_campaign as v1  # noqa: E402
from datasets.registry import load_split  # noqa: E402

CELL = 'e1/e1_spiral_pca/coefficients'
DATA = ROOT/'data/lid_benchmarks_exact/benchmarks'
PILOT = ROOT/'paper/notes/prior_pointiness_20261119/seed_pilot/runs/rectified_flow'
HERE = Path(__file__).resolve().parent
K_DRAWS = 64
EVAL_SEED = 20261120
TIME_MIN, TIME_MAX = 0.001, 1.0


def pilot_dir(seed):
    return PILOT/f'seed{seed}'/CELL.replace('/', '__')


def load_cell(load_test=False):
    """Return dict with float64 numpy arrays fit, holdout (and test) normalised by the protocol normalization."""
    cfg, cells = inventory()
    cell = next(c for c in cells if c.key == CELL)
    loaded = load_split(DATA, dataset_spec(cell), 'train', representation=cell.representation, mmap_mode='r')
    raw = np.asarray(loaded.features).reshape(len(loaded.features), -1).astype(np.float64)
    part = v1.partition_source_train(raw, loaded.lid, selection=cfg['campaign']['selection'], seed=0)
    with np.load(pilot_dir(0)/'holdout_curve.npz') as z:
        qids = np.asarray(z['query_ids'])
    assert np.array_equal(qids, part.selection_indices[:len(qids)]), 'holdout ids differ from the protocol partition'
    norm = None
    for s in range(5):
        ck = torch.load(pilot_dir(s)/'model.pt', map_location='cpu', weights_only=False)
        mean = np.asarray(torch.as_tensor(ck['normalization']['mean']).double().reshape(-1))
        scale = float(ck['normalization']['scale'])
        if norm is None:
            norm = (mean, scale)
        else:
            assert np.array_equal(norm[0], mean) and norm[1] == scale, 'pilot normalizations differ'
    mean, scale = norm
    out = dict(fit=(raw[part.fit_indices] - mean)/scale, holdout=(raw[qids] - mean)/scale,
               mean=mean, scale=scale, fit_ids=part.fit_indices, holdout_ids=qids)
    if load_test:
        test = load_split(DATA, dataset_spec(cell), 'test', representation=cell.representation, mmap_mode='r')
        traw = np.asarray(test.features).reshape(len(test.features), -1).astype(np.float64)
        out['test'] = (traw - mean)/scale
        out['test_lid'] = None if test.lid is None else np.asarray(test.lid).reshape(-1)
    return out


def eval_draws(n, d, device='cuda', k=K_DRAWS, seed=EVAL_SEED):
    """The fixed (t, z) draws: t of shape (k, n), z of shape (k, n, d), float32, from one CPU generator."""
    g = torch.Generator(device='cpu'); g.manual_seed(seed)
    t = TIME_MIN + (TIME_MAX - TIME_MIN)*torch.rand((k, n), generator=g, dtype=torch.float64)
    z = torch.randn((k, n, d), generator=g, dtype=torch.float64)
    return t.float().to(device), z.float().to(device)


@torch.no_grad()
def per_sample_loss(fn, x, t, z, chunk=16):
    """fn(x_t, condition) -> velocity. x: (n, d) float32 cuda; t: (k, n); z: (k, n, d). Returns (k, n) losses."""
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        out = []
        for a in range(0, t.shape[0], chunk):
            tt, zz = t[a:a+chunk], z[a:a+chunk]
            kk, n, d = zz.shape
            xt = tt[..., None]*x[None] + (1 - tt[..., None])*zz
            v = fn(xt.reshape(kk*n, d), (999*tt).reshape(kk*n))
            out.append((v.reshape(kk, n, d) - (x[None] - zz)).square().mean(-1))
        return torch.cat(out)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev


def evaluate(fn, x_np, k=K_DRAWS, seed=EVAL_SEED, device='cuda'):
    """Mean loss over all k*n samples, plus the (k, n) array (numpy float64) for paired comparisons."""
    x = torch.as_tensor(x_np, dtype=torch.float32, device=device)
    t, z = eval_draws(len(x), x.shape[1], device, k, seed)
    ls = per_sample_loss(fn, x, t, z).double().cpu().numpy()
    return float(ls.mean()), ls, t.double().cpu().numpy()


def paired(ls_a, ls_b):
    """Paired difference a - b of two (k, n) loss arrays on the same draws: mean and its sd (over points,
    each point's K-draw average treated as one unit, so the sd reflects resampling the 1000 points)."""
    da = (ls_a - ls_b).mean(0)  # per point
    return float(da.mean()), float(da.std(ddof=1)/np.sqrt(len(da)))
