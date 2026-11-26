"""Common-random-number subset of the held-out loss draws of heldout_loss.py -> loss_exact/draws_<task>.npz.

heldout_loss.py, per model: CUDA generator g seeded 20261121 (t, then the N(0, I_30) draw) and a second CUDA generator gr
seeded 20261122 (radius draws of the noise source); first chunk = 16 draws per point for all 1000 held-out points, row
j*1000 + i = draw j of point i:  t = 0.001 + 0.999 U (float32),  Z = safe_gent_noise(G, beta, nu, gr),  Y = t X + (1-t) Z.
We regenerate exactly that first chunk (same calls, same order, float32 on CUDA) for every source and keep points
i < P = 256 and draws j < 16 (a documented subset: the first 16 of the 64 draws of the first 256 held-out points).
t and G are the same for all sources (and tasks); Z differs by the radius.  X = held-out source-train points
(train/coefficients.npy rows holdout_curve.npz query_ids, identical for all models of a task), normalised with the
checkpoint mean / scale (identical for all models of a task), float32, exactly as heldout_loss.py.
Stored per task: x (P, 30), t (P, J), z (S, P, J, 30), y (S, P, J, 30) float32, sources, normalisation mean/scale.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
GRID = HERE.parent
CODE = Path('/home/coder/project/lid-repo/worktrees/lid-gent-flow-20261120')
DATA = Path('/home/coder/project/lid-repo/data/lid_benchmarks_exact/benchmarks')
sys.path.insert(0, str(CODE)); sys.path.insert(0, str(GRID))
from safe_noise import safe_gent_noise                         # noqa: E402

N, D, CHUNK, SEED, RADIUS_SEED = 1000, 30, 16, 20261121, 20261122
P, J = 256, 16
SOURCES = [f'b{b}_n{n}' for b in ['2', '3', '4', '8'] for n in ['2.5', '3', '5', '10', '30', 'inf']] + ['binf_ninf']
TASKS = ['e1__e1_spiral_pca__coefficients', 'e2__e2_uniform_pca__coefficients', 'e6__e6_exp_pca__coefficients',
         'e7__e7_crescent_moon_radius3.0__coefficients', 'e8__e8_gaussian4_pca__coefficients',
         'e8__e8_spaghetti_pca__coefficients', 'e8__e8_sphere4_pca__coefficients']


def first_chunk(beta, nu):
    g = torch.Generator(device='cuda'); g.manual_seed(SEED)
    gr = torch.Generator(device='cuda'); gr.manual_seed(RADIUS_SEED)
    t = 0.001+0.999*torch.rand(CHUNK*N, device='cuda', generator=g)
    z = safe_gent_noise(torch.randn(CHUNK*N, D, device='cuda', generator=g), beta, nu, gr)
    return t, z


def main():
    rows = (np.arange(J)[None, :]*N+np.arange(P)[:, None]).ravel()       # (P*J,) point-major
    tz = {}
    for src in SOURCES:
        b, n = src[1:].split('_n')
        t, z = first_chunk(float(b), float(n))
        tz[src] = (t, z)
    t0 = tz[SOURCES[0]][0]
    assert all(torch.equal(tz[s][0], t0) for s in SOURCES)
    for task in TASKS:
        run = GRID/'runs/b2_ninf/seed0'/task
        ck = torch.load(run/'model.pt', map_location='cpu', weights_only=False)['normalization']
        r = json.loads((run/'complete.json').read_text())
        ds = r['cell']['dataset']
        ids = np.load(run/'holdout_curve.npz')['query_ids']
        raw = torch.as_tensor(np.load(DATA/ds/'train'/'coefficients.npy')[ids], dtype=torch.float32, device='cuda')
        mean = torch.as_tensor(np.asarray(ck['mean']), dtype=torch.float32, device='cuda').reshape(1, -1)
        x = (raw-mean)/float(ck['scale'])
        xx = x.repeat(CHUNK, 1)
        Y, Zs = [], []
        for src in SOURCES:
            t, z = tz[src]
            y = t[:, None]*xx+(1-t[:, None])*z
            Y.append(y[rows].reshape(P, J, D).cpu().numpy()); Zs.append(z[rows].reshape(P, J, D).cpu().numpy())
        np.savez_compressed(HERE/f'draws_{task}.npz', x=x[:P].cpu().numpy(), t=t0[rows].reshape(P, J).cpu().numpy(),
                            z=np.stack(Zs), y=np.stack(Y), sources=np.array(SOURCES), mean=np.asarray(ck['mean'], dtype=np.float64),
                            scale=float(ck['scale']), raw_x=raw[:P].cpu().numpy().astype(np.float64), query_ids=ids[:P], dataset=ds)
        print(task, 'x', tuple(x.shape), 'scale', float(ck['scale']))


if __name__ == '__main__':
    main()
