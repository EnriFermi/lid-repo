"""One fixed checkpoint, holdout FM loss under the validation noise draws of different seeds (seed + 1_000_003).

  PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=0 \
  /home/coder/project/lid-repo/.venv/bin/python -B validation_draw_check.py e1/e1_spiral_pca/coefficients ...
"""
import sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, '/home/coder/project/lid-repo')
from experiments.fair_campaign import inventory, dataset_spec
from datasets.registry import load_split
from models import training
RUNS = Path('/home/coder/project/lid-repo/paper/notes/prior_pointiness_20261119/seed_pilot/runs/rectified_flow')
DATA = Path('/home/coder/project/lid-repo/data/lid_benchmarks_exact/benchmarks')
cfg, cells = inventory()
for key in sys.argv[1:]:
    cell = next(c for c in cells if c.key == key)
    loaded = load_split(DATA, dataset_spec(cell), 'train', representation=cell.representation, mmap_mode='r')
    raw = np.asarray(loaded.features).reshape(len(loaded.features), -1)
    d = RUNS/'seed0'/key.replace('/', '__')
    with np.load(d/'holdout_curve.npz') as z:
        hold = raw[z['query_ids']]
    print(key, 'holdout', hold.shape)
    for model_seed in (0, 1):
        res = training.load_checkpoint(RUNS/f'seed{model_seed}'/key.replace('/', '__')/'model.pt', device='cuda')
        vals = [training.evaluate_native_loss(res, hold, seed=s + 1_000_003) for s in range(10)]
        print(f"  model of seed {model_seed}: loss under validation draws of seeds 0..9: "
              + ", ".join(f"{v:.4f}" for v in vals) + f"   (sd {np.std(vals, ddof=1):.4f}, range {min(vals):.4f}-{max(vals):.4f})")
