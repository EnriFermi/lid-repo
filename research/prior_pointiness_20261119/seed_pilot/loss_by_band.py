"""FM loss of every seed on IDENTICAL triples, restricted to noise bands. Per task and per band [lam_lo, lam_hi] of
lambda = (1 - t)/t (equivalently t in [1/(1+lam_hi), 1/(1+lam_lo)]): x = the 1000 protocol holdout points,
t ~ U on that t-interval (the training distribution of t restricted to the band), z ~ N(0, I_D), K = 32 draws per point
from one generator per (task, band) (seed 7000 + band index), identical for all seeds and checkpoints.
Loss = mean over triples of the coordinate-mean squared error (v(x_t, 999 t) - (x - z))^2. Final raw weights (step 128000).
Reported per band: mean over seeds, sd over seeds, max - min over seeds, and the typical paired standard error of a
seed-to-seed difference (sd over points of the per-point difference / sqrt(1000), median over seed pairs). Also the sd over
seeds of the test-mean Full LID curve at the band's grid lambdas (lid_seed_spread.json).
Writes loss_by_band.json."""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, '/home/coder/project/lid-repo')
from experiments.fair_campaign import inventory, dataset_spec
from datasets.registry import load_split
from models import training

HERE = Path(__file__).resolve().parent
RUNS = HERE/'runs/rectified_flow'
DATA = Path('/home/coder/project/lid-repo/data/lid_benchmarks_exact/benchmarks')
CELLS = [('e1/e1_spiral_pca/coefficients', 'spiral'), ('e2/e2_uniform_pca/coefficients', 'uniform'),
         ('e6/e6_exp_pca/coefficients', 'exp'), ('e7/e7_crescent_moon_radius3.0/coefficients', 'crescent'),
         ('e8/e8_gaussian4_pca/coefficients', 'gaussian4'), ('e8/e8_spaghetti_pca/coefficients', 'spaghetti'),
         ('e8/e8_sphere4_pca/coefficients', 'sphere4')]
BANDS = [(0.0039, 0.01), (0.01, 0.03), (0.03, 0.1), (0.1, 0.3), (0.3, 1), (1, 3), (3, 10), (10, 100), (100, 1000)]
K = 32
torch.backends.cuda.matmul.allow_tf32 = False
dev = 'cuda'


@torch.no_grad()
def per_point(model, x, t, z):                              # t (K, n), z (K, n, D) -> (n,) mean over K
    acc = torch.zeros(len(x), dtype=torch.float64, device=dev)
    for k in range(K):
        xt = t[k][:, None]*x + (1 - t[k])[:, None]*z[k]
        acc += (model(xt, 999*t[k]) - (x - z[k])).square().mean(1).double()
    return (acc/K).cpu().numpy()


def main():
    _, cells = inventory()
    spread = json.loads((HERE/'lid_seed_spread.json').read_text())
    report = {}
    for key, name in CELLS:
        cell = next(c for c in cells if c.key == key)
        loaded = load_split(DATA, dataset_spec(cell), 'train', representation=cell.representation, mmap_mode='r')
        raw = np.asarray(loaded.features).reshape(len(loaded.features), -1)
        with np.load(RUNS/'seed0'/key.replace('/', '__')/'holdout_curve.npz') as z_:
            hold = raw[z_['query_ids']]
        models = []
        for s in range(5):
            res = training.load_checkpoint(RUNS/f'seed{s}'/key.replace('/', '__')/'model.pt', device=dev)
            m = res.model.eval(); m.load_state_dict(res.final_model_state, strict=True)
            x = ((torch.as_tensor(hold, dtype=torch.float64) - torch.as_tensor(res.normalization_mean, dtype=torch.float64).reshape(1, -1))
                 / float(res.normalization_scale)).float().to(dev)
            models.append((m, x))
        lam_grid = np.asarray(spread[name]['lam']); csd = np.asarray(spread[name]['curve_sd'])
        rows = []
        for b, (lo, hi) in enumerate(BANDS):
            g = torch.Generator().manual_seed(7000 + b)
            t_lo, t_hi = 1/(1 + hi), 1/(1 + lo)
            t = (t_lo + (t_hi - t_lo)*torch.rand((K, len(hold)), generator=g, dtype=torch.float64)).float().to(dev)
            z = torch.randn((K, len(hold), hold.shape[1]), generator=g, dtype=torch.float64).float().to(dev)
            L = np.stack([per_point(m, x, t, z) for m, x in models])          # (seed, n)
            means = L.mean(1)
            se = np.median([np.std(L[i] - L[j], ddof=1)/np.sqrt(L.shape[1]) for i, j in itertools.combinations(range(5), 2)])
            inb = (lam_grid >= lo) & (lam_grid <= hi)
            rows.append(dict(lam=[lo, hi], t=[t_lo, t_hi], seed_means=means.tolist(), mean=float(means.mean()),
                             sd=float(means.std(ddof=1)), range=float(means.max() - means.min()), pair_se=float(se),
                             lid_curve_sd=float(csd[inb].mean()) if inb.any() else None))
            r = rows[-1]
            print(f"{name:10s} lam [{lo:g},{hi:g}] t [{t_lo:.4f},{t_hi:.4f}]: loss mean {r['mean']:.4g}, sd over seeds {r['sd']:.3g} "
                  f"({100*r['sd']/r['mean']:.2f}%), range {r['range']:.3g}, paired SE {se:.2g}, ratio sd/SE {r['sd']/se:.1f} | "
                  f"LID curve sd {r['lid_curve_sd'] if r['lid_curve_sd'] is None else round(r['lid_curve_sd'], 3)}", flush=True)
        report[name] = rows
    (HERE/'loss_by_band.json').write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
