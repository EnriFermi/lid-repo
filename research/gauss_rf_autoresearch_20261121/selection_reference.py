"""Exact Gaussian-source references (Full, Response) on the SELECTION set, with the code of seed_pilot/exact_reference.py.

Selection set = first 256 of the protocol's 1000 held-out source-train points per task (grid holdout_curve.npz
query_ids[:256]), raw coefficients; lam_raw = lam * scale with the protocol normalisation scale of the task (read from
the grid's b2_ninf seed-0 training checkpoint). Same functions, node counts and thinning as the test reference.
Check: the same call on the first 8 TEST points reproduces exact_reference.npz (printed max |diff|).
Writes results/selection_reference.npz: <name>__x (256,30) raw, <name>__ids, <name>__lam, <name>__Tref, <name>__Fref.

  CUDA_VISIBLE_DEVICES=0 .venv/bin/python -B selection_reference.py
"""
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, '/home/coder/project/lid-repo/paper/notes/prior_pointiness_20261119/seed_pilot')
import exact_reference as er                      # noqa: E402  (main checkout imports, read-only, as the original)
from experiments.fair_campaign import inventory, dataset_spec   # noqa: E402
from datasets.registry import load_split           # noqa: E402

HERE = Path(__file__).resolve().parent
GRID = Path('/home/coder/project/lid-repo/paper/notes/prior_pointiness_20261119/gent_grid_winner')
N_SEL = 256


def reference(kind, y, lr):
    if kind in ('uniform', 'gaussian4', 'sphere4'):
        f = dict(uniform=er.ref_uniform, gaussian4=er.ref_gaussian4, sphere4=er.ref_sphere4)[kind]
        AC = [f(y, l) for l in lr]
        A = np.stack([a for a, _ in AC], 1); C = np.stack([c for _, c in AC], 1)
    elif kind == 'spiral':
        t = (torch.arange(40_000_000, dtype=er.f64, device=er.dev)+0.5)*(99/40_000_000)+1
        G = torch.stack([torch.sin(t*t)/t, torch.cos(t*t)/t], 1); del t
        A, C = er.quad_curve(G, y, lr, 2, node_gap=2.3*99/40_000_000); del G
    elif kind == 'spaghetti':
        th = (torch.arange(10_000_000, dtype=er.f64, device=er.dev)+0.5)*(2*math.pi/10_000_000)
        G = torch.stack([torch.sin((i+2)*th) for i in range(20)], 1); del th
        A, C = er.quad_curve(G, y, lr, 20, node_gap=57.6*2*math.pi/10_000_000); del G
    elif kind == 'exp':
        A, C = er.ref_exp(y, lr)
    else:
        A, C = er.ref_crescent(y, lr)
    torch.cuda.empty_cache()
    return A/lr[None]**2, (A-C)/lr[None]**2


def main():
    _, cells = inventory()
    ex = np.load(er.HERE/'exact_reference.npz')
    out = {}
    for key, name, kind in er.CELLS:
        t0 = time.time()
        cell = next(c for c in cells if c.key == key); spec = dataset_spec(cell)
        tr = np.asarray(load_split(er.DATA, spec, 'train', representation=cell.representation, mmap_mode='r').features,
                        dtype=np.float64).reshape(-1, 30)
        te = np.asarray(load_split(er.DATA, spec, 'test', representation=cell.representation, mmap_mode='r').features,
                        dtype=np.float64).reshape(-1, 30)
        tagd = key.replace('/', '__')
        ids = np.load(GRID/'runs/b2_ninf/seed0'/tagd/'holdout_curve.npz')['query_ids'][:N_SEL]
        for s in (1, 2):
            assert np.array_equal(ids, np.load(GRID/f'runs/b2_ninf/seed{s}'/tagd/'holdout_curve.npz')['query_ids'][:N_SEL])
        scales = []
        for s in range(3):
            ck = torch.load(GRID/f'training/b2_ninf/seed{s}'/tagd/'checkpoints/step0070000.pt', map_location='cpu',
                            weights_only=False)
            scales.append(float(ck['normalization']['scale']))
        assert len(set(scales)) == 1, scales
        scale = scales[0]
        lam = ex[f'{name}__lam']; lr = lam*scale
        y = tr[ids]
        Fref, Tref = reference(kind, y, lr)
        F8, T8 = reference(kind, te[:8], lr)
        dF = np.abs(F8-ex[f'{name}__Fref'][:8]).max(); dT = np.abs(T8-ex[f'{name}__Tref'][:8]).max()
        print(f'{name}: {time.time()-t0:.0f}s  scale {scale:.6g}  test-8 check max|dF| {dF:.2e} max|dT| {dT:.2e}  '
              f'sel mean Tref by lam {np.round(Tref.mean(0)[::4], 3).tolist()}', flush=True)
        out.update({f'{name}__x': y, f'{name}__ids': ids, f'{name}__lam': lam, f'{name}__Tref': Tref,
                    f'{name}__Fref': Fref, f'{name}__check_dF': dF, f'{name}__check_dT': dT})
    (HERE/'results').mkdir(exist_ok=True)
    np.savez_compressed(HERE/'results/selection_reference.npz', **out)
    print('written', HERE/'results/selection_reference.npz')


if __name__ == '__main__':
    main()
