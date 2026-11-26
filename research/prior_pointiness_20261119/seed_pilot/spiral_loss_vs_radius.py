"""Spiral: per-sample RF loss at large noise (t in [0.001, 0.1]) vs the holdout point's distance from the data mean.

Seed-0 checkpoint, the 1000 protocol holdout points (normalised as in training), 50 draws (t ~ U[0.001, 0.1],
z ~ N(0, I_30)) per point; l = mean over coordinates of (v(x_t, 999 t) - (x - z))^2. CPU only.

  OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 /home/coder/project/lid-repo/.venv/bin/python -B spiral_loss_vs_radius.py
"""
import sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, '/home/coder/project/lid-repo')
from experiments.fair_campaign import inventory, dataset_spec
from datasets.registry import load_split
from models import training
torch.set_num_threads(4)
key = 'e1/e1_spiral_pca/coefficients'
run = Path(__file__).resolve().parent/'runs/rectified_flow/seed0/e1__e1_spiral_pca__coefficients'
cfg_, cells = inventory(); cell = next(c for c in cells if c.key == key)
loaded = load_split(Path('/home/coder/project/lid-repo/data/lid_benchmarks_exact/benchmarks'), dataset_spec(cell), 'train',
                    representation=cell.representation, mmap_mode='r')
raw = np.asarray(loaded.features).reshape(len(loaded.features), -1)
with np.load(run/'holdout_curve.npz') as z: hold = raw[z['query_ids']]
res = training.load_checkpoint(run/'model.pt', device='cpu')
x = ((torch.as_tensor(hold, dtype=torch.float64) - torch.as_tensor(res.normalization_mean, dtype=torch.float64).reshape(1, -1))
     / float(res.normalization_scale)).float()
r = x.norm(dim=1).numpy()                       # distance from the (normalised) data mean
g = torch.Generator().manual_seed(7); L = []
with torch.no_grad():
    for _ in range(50):
        t = 0.001 + 0.099*torch.rand(len(x), generator=g); z = torch.randn(x.shape, generator=g)
        L.append((res.model(t[:, None]*x + (1-t)[:, None]*z, 999*t) - (x - z)).square().mean(1).numpy())
l = np.mean(L, 0)                               # per point: mean loss over the 50 large-noise draws
order = np.argsort(-r)
print(f"distance from mean |x|: median {np.median(r):.3f}, 90% {np.quantile(r, .9):.3f}, 99% {np.quantile(r, .99):.3f}, max {r.max():.3f}")
print(f"corr(|x|^2, loss) = {np.corrcoef(r**2, l)[0, 1]:.3f};  mean |x|^2 / D = {np.mean(r**2)/x.shape[1]:.3f}, mean loss = {l.mean():.3f}")
for q in (10, 50, 100):
    print(f"farthest {q} of 1000 points (|x| >= {r[order[q-1]]:.3f}) carry {l[order[:q]].sum()/l.sum():.0%} of the large-noise loss")
for lo_, hi_ in ((0, .5), (.5, .9), (.9, .99), (.99, 1)):
    m = (r >= np.quantile(r, lo_)) & (r <= np.quantile(r, hi_))
    print(f"  |x| quantile {lo_:.2f}-{hi_:.2f}: mean |x|^2/D {np.mean(r[m]**2)/x.shape[1]:.3f}, mean loss {l[m].mean():.3f}")
