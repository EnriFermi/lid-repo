"""FM loss of every seed on IDENTICAL triples with t restricted by a threshold: t < tau (t ~ U[0.001, tau]) and t > tau
(t ~ U[tau, 1]). x = the 1000 protocol holdout points, z ~ N(0, I_D), K = 32 draws per point, one generator per
(task, direction, tau), identical for all seeds. Final raw weights. Writes loss_threshold.json."""
import json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, '/home/coder/project/lid-repo')
from experiments.fair_campaign import inventory, dataset_spec
from datasets.registry import load_split
from models import training
HERE = Path(__file__).resolve().parent; RUNS = HERE/'runs/rectified_flow'
DATA = Path('/home/coder/project/lid-repo/data/lid_benchmarks_exact/benchmarks')
CELLS = [('e1/e1_spiral_pca/coefficients', 'spiral'), ('e2/e2_uniform_pca/coefficients', 'uniform'),
         ('e6/e6_exp_pca/coefficients', 'exp'), ('e7/e7_crescent_moon_radius3.0/coefficients', 'crescent'),
         ('e8/e8_gaussian4_pca/coefficients', 'gaussian4'), ('e8/e8_spaghetti_pca/coefficients', 'spaghetti'),
         ('e8/e8_sphere4_pca/coefficients', 'sphere4')]
SPECS = [('<', 0.1), ('<', 0.5), ('<', 0.9), ('<', 0.97), ('<', 0.99), ('<', 1.0), ('>', 0.5), ('>', 0.9), ('>', 0.97), ('>', 0.99)]
K = 32; dev = 'cuda'; torch.backends.cuda.matmul.allow_tf32 = False

@torch.no_grad()
def loss(m, x, t, z):
    acc = 0.0
    for k in range(K):
        xt = t[k][:, None]*x + (1 - t[k])[:, None]*z[k]
        acc += float((m(xt, 999*t[k]) - (x - z[k])).square().mean(1).double().mean())
    return acc/K

_, cells = inventory(); rep = {}
for key, name in CELLS:
    cell = next(c for c in cells if c.key == key)
    raw = np.asarray(load_split(DATA, dataset_spec(cell), 'train', representation=cell.representation, mmap_mode='r').features)
    raw = raw.reshape(len(raw), -1)
    with np.load(RUNS/'seed0'/key.replace('/', '__')/'holdout_curve.npz') as z_:
        hold = raw[z_['query_ids']]
    models = []
    for s in range(5):
        r = training.load_checkpoint(RUNS/f'seed{s}'/key.replace('/', '__')/'model.pt', device=dev)
        m = r.model.eval(); m.load_state_dict(r.final_model_state, strict=True)
        x = ((torch.as_tensor(hold, dtype=torch.float64) - torch.as_tensor(r.normalization_mean, dtype=torch.float64).reshape(1, -1))
             / float(r.normalization_scale)).float().to(dev)
        models.append((m, x))
    rep[name] = {}
    for i, (op, tau) in enumerate(SPECS):
        g = torch.Generator().manual_seed(9000 + i)
        lo, hi = (0.001, tau) if op == '<' else (tau, 1.0)
        t = (lo + (hi - lo)*torch.rand((K, len(hold)), generator=g, dtype=torch.float64)).float().to(dev)
        z = torch.randn((K, len(hold), hold.shape[1]), generator=g, dtype=torch.float64).float().to(dev)
        v = [loss(m, x, t, z) for m, x in models]
        rep[name][f't{op}{tau}'] = v
        print(f"{name:10s} t {op} {tau:<5}: " + '  '.join(f'{u:.4f}' for u in v), flush=True)
(HERE/'loss_threshold.json').write_text(json.dumps(rep, indent=1))
