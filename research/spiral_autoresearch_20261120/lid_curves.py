"""Full LID curves on the test split (1000 points, 29-point common lambda grid) for trained cores of this study,
with the repo's prediction path (fair_campaign: v2._prediction_curve(training.predict_lid, ...), exact Jacobian trace
for vector data). The core is plugged into the seed-0 pilot NativeField (field.core = our core), so the readout,
normalization and lambda grid are exactly the protocol's.

Check first: the unmodified pilot seed-0 model must reproduce its stored test_scale_curves.npz.

  cd /home/coder/project/lid-repo && PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=0 \
    .venv/bin/python -B paper/notes/spiral_autoresearch_20261120/lid_curves.py run_name [run_name ...]
"""
from pathlib import Path
import argparse
import json
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import train as tr  # noqa: E402
from experiments import fair_campaign as fc, global_campaign_v2 as v2  # noqa: E402
from experiments import fair_measurements as measurement, fair_outputs as outputs  # noqa: E402
from experiments.fair_protocol import geometry  # noqa: E402
from experiments.fair_campaign import inventory, dataset_spec  # noqa: E402
from datasets.registry import load_split  # noqa: E402
from models import training  # noqa: E402

OUT = common.HERE/'results'/'lid_curves'


def curve(res, queries, scales):
    geo = geometry('e1_spiral_pca', 'coefficients', (30,))
    spec = fc.prediction_spec('rectified_flow', geo, res.config)
    primary = outputs.readouts('rectified_flow')[0]
    assert primary == 'full'
    return v2._prediction_curve(training.predict_lid, res, queries, np.asarray(scales), model=spec, seed=0,
                                batch_size=128, readout=primary)


def main():
    p = argparse.ArgumentParser(); p.add_argument('runs', nargs='*'); p.add_argument('--pilot-final', action='store_true')
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    cfg, cells = inventory()
    cell = next(c for c in cells if c.key == common.CELL)
    test = load_split(common.DATA, dataset_spec(cell), 'test', representation=cell.representation, mmap_mode='r')
    queries = np.asarray(test.features).reshape(len(test.features), -1)
    train = load_split(common.DATA, dataset_spec(cell), 'train', representation=cell.representation, mmap_mode='r')
    with np.load(common.pilot_dir(0)/'holdout_curve.npz') as z:
        hq = np.asarray(train.features).reshape(len(train.features), -1)[z['query_ids']]
    res = training.load_checkpoint(common.pilot_dir(0)/'model.pt', device='cuda')
    scales = measurement.model_scales(res.config)
    with np.load(common.pilot_dir(0)/'test_scale_curves.npz') as z:
        stored_scales, stored = z['common_scales'], z['common_prediction']
    assert np.allclose(scales, stored_scales)
    check = OUT/'check_pilot_s0.json'
    if not check.exists():
        c0 = curve(res, queries, scales)
        err = float(np.abs(c0 - stored).max())
        json.dump(dict(max_abs_diff_vs_stored=err), open(check, 'w'))
        print('pilot seed 0 reproduction: max |diff| =', err, flush=True)
        assert err < 1e-3, err
    if a.pilot_final:
        for s in range(5):
            r = training.load_checkpoint(common.pilot_dir(s)/'model.pt', device='cuda')
            r.model.load_state_dict(r.final_model_state)
            np.savez_compressed(OUT/f'pilot_s{s}_final.npz', scales=scales, prediction=curve(r, queries, scales),
                                holdout_prediction=curve(r, hq, scales))
            print('pilot final', s, flush=True)
    for name in a.runs:
        if (OUT/f'{name}.npz').exists() and 'holdout_prediction' in np.load(OUT/f'{name}.npz').files:
            continue
        ck = torch.load(tr.RUNS/name/'model.pt', map_location='cpu', weights_only=False)
        ns = argparse.Namespace(**ck['args'])
        core = tr.build(ns, 30).cuda().eval()
        core.load_state_dict(ck['ema_state'])
        res.model.core = core
        c = curve(res, queries, scales)
        np.savez_compressed(OUT/f'{name}.npz', scales=scales, prediction=c, holdout_prediction=curve(res, hq, scales))
        print(name, 'done', flush=True)


if __name__ == '__main__':
    main()
