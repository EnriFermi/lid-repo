"""Where the holdout FM-loss variance comes from: per-sample RF loss of one fixed checkpoint vs the time t.

Per-sample loss (as in training/validation): l = mean over the D coordinates of (v(x_t, 999 t) - (x - z))^2 with
x_t = t x + (1 - t) z, t ~ Uniform[time_min, time_max], z ~ N(0, I_D), x = a holdout point (normalised as in training).
R draws per holdout point. Prints the mean and sd of l per t-decile, each decile's share of the mean loss, the share of
the largest 1% of samples, and the implied sd of a 1000-sample validation estimate (sd_l / sqrt(1000)).

  PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=0 \
  /home/coder/project/lid-repo/.venv/bin/python -B validation_loss_anatomy.py e1/e1_spiral_pca/coefficients ...
"""
import sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, '/home/coder/project/lid-repo')
from experiments.fair_campaign import inventory, dataset_spec
from datasets.registry import load_split
from models import training, native_tasks
RUNS = Path(__file__).resolve().parent/'runs/rectified_flow'
DATA = Path('/home/coder/project/lid-repo/data/lid_benchmarks_exact/benchmarks')
R = 100
cfg_, cells = inventory()
for key in sys.argv[1:]:
    cell = next(c for c in cells if c.key == key)
    loaded = load_split(DATA, dataset_spec(cell), 'train', representation=cell.representation, mmap_mode='r')
    raw = np.asarray(loaded.features).reshape(len(loaded.features), -1)
    run = RUNS/'seed0'/key.replace('/', '__')
    with np.load(run/'holdout_curve.npz') as z:
        hold = torch.as_tensor(raw[z['query_ids']])
    res = training.load_checkpoint(run/'model.pt', device='cuda')
    p = next(res.model.parameters())
    x = ((hold.to(torch.float64) - torch.as_tensor(res.normalization_mean, dtype=torch.float64).reshape(1, -1).cpu())
         / torch.as_tensor(res.normalization_scale, dtype=torch.float64).cpu()).to(p.device, p.dtype)
    g = torch.Generator(device=p.device); g.manual_seed(12345)
    ts, ls = [], []
    res.model.eval()
    with torch.no_grad():
        for _ in range(R):
            n = len(x)
            t = res.config.time_min + (res.config.time_max - res.config.time_min)*torch.rand(n, device=p.device, dtype=p.dtype, generator=g)
            zz = torch.randn(x.shape, device=p.device, dtype=p.dtype, generator=g)
            xt = t[:, None]*x + (1 - t)[:, None]*zz
            l = (res.model(xt, 999*t) - (x - zz)).square().mean(1)
            ts.append(t.cpu().numpy()); ls.append(l.cpu().numpy())
    t, l = np.concatenate(ts), np.concatenate(ls)
    print(f"{key}: D = {x.shape[1]}, mean loss {l.mean():.4f}, per-sample sd {l.std():.4f}, "
          f"implied sd of a 1000-sample estimate {l.std()/np.sqrt(1000):.4f}")
    q = np.quantile(l, .99); print(f"  largest 1% of samples (l > {q:.2f}) carry {l[l > q].sum()/l.sum():.0%} of the mean loss")
    edges = np.quantile(t, np.linspace(0, 1, 11))
    for a, b in zip(edges[:-1], edges[1:]):
        m = (t >= a) & (t <= b)
        lam_lo, lam_hi = (1 - b)/b, (1 - a)/a
        print(f"  t in [{a:.2f}, {b:.2f}] (lambda {lam_lo:7.3f}..{lam_hi:7.1f}): mean {l[m].mean():.4f}  sd {l[m].std():.4f}  "
              f"share of mean {l[m].sum()/l.sum():5.1%}  share of variance {((l[m]-l.mean())**2).sum()/((l-l.mean())**2).sum():5.1%}")
