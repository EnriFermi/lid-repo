"""Reference Full LID curve of the empirical-Bayes velocity (posterior over the 99k fit points, not a trained model),
through exactly the same readout path as lid_curves.py (the EB velocity is plugged in as field.core).

EB velocity: v(x_t, 999 t) = (E[X | x_t] - x_t)/(1 - t), E over X ~ empirical fit distribution with weights
prop. to N(x_t; t X, (1 - t)^2 I). Meaningful only where the noise scale lambda is well above the spacing of the fit
points along the curve (median nearest-neighbour distance of holdout to fit points 0.0055, 90% quantile 0.033):
at smaller lambda the posterior collapses on single fit points (memorisation) and the curve drops to 0.

  cd /home/coder/project/lid-repo && PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=0 \
    .venv/bin/python -B paper/notes/spiral_autoresearch_20261120/eb_lid.py
"""
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import lid_curves as lc  # noqa: E402
from experiments import fair_measurements as measurement  # noqa: E402
from experiments.fair_campaign import inventory, dataset_spec  # noqa: E402
from datasets.registry import load_split  # noqa: E402
from models import training  # noqa: E402


class EBCore(nn.Module):
    def __init__(self, fit):
        super().__init__()
        self.register_buffer('F', torch.as_tensor(fit[:, :2], dtype=torch.float64))
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, xt, cond):
        t = cond.double()/999; y = xt.double(); s = 1 - t
        F = self.F
        d2 = (y[:, :2]**2).sum(1, keepdim=True) - 2*t[:, None]*(y[:, :2] @ F.T) + t[:, None]**2*(F*F).sum(1)[None]
        w = torch.softmax(-d2/(2*s[:, None]**2), 1)
        ex = torch.cat((w @ F, torch.zeros_like(y[:, 2:])), 1)
        return ((ex - y)/s[:, None]).float() + 0*self.dummy


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    c = common.load_cell()
    cfg, cells = inventory()
    cell = next(x for x in cells if x.key == common.CELL)
    test = load_split(common.DATA, dataset_spec(cell), 'test', representation=cell.representation, mmap_mode='r')
    queries = np.asarray(test.features).reshape(len(test.features), -1)
    res = training.load_checkpoint(common.pilot_dir(0)/'model.pt', device='cuda')
    scales = measurement.model_scales(res.config)
    res.model.core = EBCore(c['fit']).cuda()
    curve = lc.curve(res, queries, scales)
    np.savez_compressed(lc.OUT/'empirical_bayes.npz', scales=scales, prediction=curve)
    print(' '.join(f'{x:5.2f}' for x in curve.mean(0)))


if __name__ == '__main__':
    main()
