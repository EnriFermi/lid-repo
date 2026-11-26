"""Holdout FM loss of every seed's checkpoints on IDENTICAL triples (x, t, z), per task. CPU only.

Per task: x = the 1000 protocol holdout points (normalised with the protocol normalisation, identical for all seeds),
t ~ U[0.001, 1], z ~ N(0, I_D), K = 64 draws per point from one CPU generator (seed 2026), the same 64 000 triples
for every seed and checkpoint. Loss = mean over triples of the coordinate-mean squared error
(v(x_t, 999 t) - (x - z))^2, x_t = t x + (1 - t) z. Checkpoints: the protocol-selected weights (model.pt) and the
final raw weights of step 128000 (final_model_state). Also reported: the protocol's own value for the selected
checkpoint (native_validation_loss: one triple per point, t, z drawn from the seed-specific generator) and the loss on
the first of the 64 common draw sets alone (one identical triple per point, protocol-sized).

  OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= /home/coder/project/lid-repo/.venv/bin/python -B common_triples_eval.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, '/home/coder/project/lid-repo')
from experiments.fair_campaign import inventory, dataset_spec
from datasets.registry import load_split
from models import training

torch.set_num_threads(8)
HERE = Path(__file__).resolve().parent
RUNS = HERE/'runs/rectified_flow'
DATA = Path('/home/coder/project/lid-repo/data/lid_benchmarks_exact/benchmarks')
CELLS = [('e1/e1_spiral_pca/coefficients', 'spiral'), ('e2/e2_uniform_pca/coefficients', 'uniform'),
         ('e6/e6_exp_pca/coefficients', 'exp'), ('e7/e7_crescent_moon_radius3.0/coefficients', 'crescent'),
         ('e8/e8_gaussian4_pca/coefficients', 'gaussian4'), ('e8/e8_spaghetti_pca/coefficients', 'spaghetti'),
         ('e8/e8_sphere4_pca/coefficients', 'sphere4')]
K = 64


@torch.no_grad()
def losses(model, x, t, z):
    out = []
    for k in range(K):
        xt = t[k][:, None]*x + (1 - t[k])[:, None]*z[k]
        out.append((model(xt, 999*t[k]) - (x - z[k])).square().mean(1))
    return torch.stack(out).double().numpy()          # (K, n)


def main():
    cfg_, cells = inventory()
    report = {}
    for key, name in CELLS:
        cell = next(c for c in cells if c.key == key)
        loaded = load_split(DATA, dataset_spec(cell), 'train', representation=cell.representation, mmap_mode='r')
        raw = np.asarray(loaded.features).reshape(len(loaded.features), -1)
        d0 = RUNS/'seed0'/key.replace('/', '__')
        with np.load(d0/'holdout_curve.npz') as z_:
            hold = raw[z_['query_ids']]
        g = torch.Generator().manual_seed(2026)
        t = 0.001 + 0.999*torch.rand((K, len(hold)), generator=g, dtype=torch.float64)
        z = torch.randn((K, len(hold), hold.shape[1]), generator=g, dtype=torch.float64)
        rows = {}
        for s in range(5):
            run = RUNS/f'seed{s}'/key.replace('/', '__')
            res = training.load_checkpoint(run/'model.pt', device='cpu')
            x = ((torch.as_tensor(hold, dtype=torch.float64) - torch.as_tensor(res.normalization_mean, dtype=torch.float64).reshape(1, -1))
                 / float(res.normalization_scale)).float()
            model = res.model.eval()
            sel = losses(model, x, t.float(), z.float())
            model.load_state_dict(res.final_model_state, strict=True)
            fin = losses(model, x, t.float(), z.float())
            c = json.loads((run/'complete.json').read_text())
            rows[s] = dict(own_protocol_selected=float(c['native_validation_loss']), best_step=c['best_step'],
                           common_selected=float(sel.mean()), common_final=float(fin.mean()),
                           common1_selected=float(sel[0].mean()), common1_final=float(fin[0].mean()))
            print(f"{name:10s} seed {s}: own {rows[s]['own_protocol_selected']:.4f} | identical triples: selected {sel.mean():.4f}, "
                  f"final {fin.mean():.4f} | one identical triple per point: selected {sel[0].mean():.4f}, final {fin[0].mean():.4f}", flush=True)
        sd = lambda k: float(np.std([r[k] for r in rows.values()], ddof=1))
        report[key] = dict(name=name, seeds=rows, **{f'sd_{k}': sd(k) for k in
                           ('own_protocol_selected', 'common_selected', 'common_final', 'common1_selected', 'common1_final')})
        e = report[key]
        print(f"{name:10s} sd over seeds: own {e['sd_own_protocol_selected']:.4f} | identical: selected {e['sd_common_selected']:.4f}, "
              f"final {e['sd_common_final']:.4f}", flush=True)
    (HERE/'common_triples_eval.json').write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
