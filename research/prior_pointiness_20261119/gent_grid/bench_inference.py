"""Per-cell selection/test inference cost: the five prediction-curve calls fair_campaign.run makes.

Holdout Full curve (29 scales x 1000 points), test Full on the common (29) and legacy (22) grids, and the
two Response curves; exact Jacobians (D = 30), batch 128, as in run(). Random queries of the cell's shape
(cost does not depend on the values). Prints seconds per cell.

  /home/coder/project/lid-repo/.venv/bin/python bench_inference.py --code-root <worktree> --checkpoint <model.pt>
"""
import argparse
from pathlib import Path
import sys
import time

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--code-root', type=Path, required=True); p.add_argument('--checkpoint', type=Path, required=True)
    a = p.parse_args()
    sys.path.insert(0, str(a.code_root.resolve()))
    import torch
    from experiments import fair_campaign as fc
    from experiments import fair_measurements as measurement
    from experiments import global_campaign_v2 as v2
    from experiments.fair_protocol import geometry
    from models import training
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    result = training.load_checkpoint(a.checkpoint, device='cuda')
    config = result.config
    geo = geometry('toy', 'coefficients', (30,))
    spec = fc.prediction_spec('rectified_flow', geo, config)
    scales = measurement.model_scales(config)
    legacy = fc.supported_grid(config, measurement.legacy_scales())
    rng = np.random.default_rng(0)
    holdout, test = rng.normal(size=(1000, 30)).astype(np.float32), rng.normal(size=(1000, 30)).astype(np.float32)
    readouts = ['full', 'response'] if config.gent_beta != 'inf' else ['response', 'response']

    def curve(q, grid, readout):
        return v2._prediction_curve(training.predict_lid, result, q, np.asarray(grid), model=spec, seed=0,
                                    batch_size=128, readout=readout)
    torch.cuda.synchronize(); start = time.time()
    curve(holdout, scales, readouts[0]); curve(test, scales, readouts[0]); curve(test, legacy, readouts[0])
    curve(test, scales, 'response'); curve(test, legacy, 'response')
    torch.cuda.synchronize()
    print(f'{{"inference_seconds_per_cell": {time.time()-start:.1f}, "checkpoint": "{a.checkpoint.parent.name}"}}', flush=True)


if __name__ == '__main__':
    main()
