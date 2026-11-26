"""Budget B: steady-state speed of the canonical train_model loop (main checkout, unmodified) alone on GPU 0.

Real cell data (fit 99000 / holdout 1000), the resolved canonical config of the seed-0 pilot cell, but shortened:
steps = 6000, terminal decay over the last 1500 and EMA from step 4500 (so the EMA cost is measured too).
Validation every 500 steps as in the canonical run. Time per step is taken from the training callback's
elapsed time between validations (steady state, excluding setup):
  B = 120000 / rate(no EMA) + 8000 / rate(with EMA) + setup (time to the first validation minus its steps).

  cd /home/coder/project/lid-repo && PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=0 \
    .venv/bin/python -B paper/notes/spiral_autoresearch_20261120/measure_canonical.py
"""
import dataclasses
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from experiments.fair_campaign import inventory, dataset_spec  # noqa: E402
from experiments import global_campaign as v1  # noqa: E402
from datasets.registry import load_split  # noqa: E402
from models import training  # noqa: E402


def main():
    cfg, cells = inventory()
    cell = next(c for c in cells if c.key == common.CELL)
    loaded = load_split(common.DATA, dataset_spec(cell), 'train', representation=cell.representation, mmap_mode='r')
    raw = loaded.features.reshape(len(loaded.features), -1)
    part = v1.partition_source_train(raw, loaded.lid, selection=cfg['campaign']['selection'], seed=0)
    actual = json.load(open(common.pilot_dir(0)/'complete.json'))['actual_config']
    config = training._coerce_config(actual)
    config = dataclasses.replace(config, steps=6000, terminal_decay_steps=1500, ema_start_step=4500)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    rows = []
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory() as d:
        training.train_model('rectified_flow', part.fit_features, part.selection_features[:1000], config,
                             Path(d)/'m.pt', log_callback=lambda r: rows.append((r['step'], time.monotonic() - t0)))
    total = time.monotonic() - t0
    st = np.array(rows)
    steps, el = st[:, 0], st[:, 1]
    i1, i2 = list(steps).index(1000), list(steps).index(4500)
    r_plain = (4500 - 1000)/(el[i2] - el[i1])
    r_ema = (6000 - 4500)/(el[-1] - el[i2])
    setup = el[0] - 500/r_plain
    budget = 120000/r_plain + 8000/r_ema + setup
    out = dict(rate_no_ema=r_plain, rate_ema=r_ema, setup_seconds=setup, total_seconds_6000=total,
               budget_seconds_128k=budget, rows=rows)
    json.dump(out, open(common.HERE/'results'/'canonical_throughput.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != 'rows'}))


if __name__ == '__main__':
    main()
