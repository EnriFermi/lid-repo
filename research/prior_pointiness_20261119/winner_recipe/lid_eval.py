"""Full LID curves (protocol readout) for cores trained by packed_train.py, exactly as
paper/notes/spiral_autoresearch_20261120/lid_curves.py does it (its curve() is imported unchanged): the core is
plugged into the seed-0 pilot NativeField (field.core = our core), then fair_campaign's prediction path
(v2._prediction_curve(training.predict_lid, ...), readout 'full', batch 128, seed 0) on the 29-point common lambda grid,
for the 1000 spiral test points (all test features, in order = pilot test_predictions query_ids) and the 1000 holdout
points (pilot holdout query_ids). FP32, TF32 off.

Check first (as lid_curves.py): the unmodified pilot seed-0 model must reproduce its stored test_scale_curves.npz
(max |diff| < 1e-3); the result is written to <out-dir>/check_pilot_s0.json and the check is skipped if that exists.

Output per model: <out-dir>/<name>.npz with scales (29,), prediction (1000, 29) = test, holdout_prediction (1000, 29).
Timing per model (test + holdout curves) is printed and appended to <out-dir>/timing.jsonl.

  cd /home/coder/project/lid-repo && PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=0 \
    .venv/bin/python -B paper/notes/prior_pointiness_20261119/winner_recipe/lid_eval.py \
    --model <pack_dir>/model_000.pt --name <name> [--model ... --name ...]
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, '/home/coder/project/lid-repo/paper/notes/spiral_autoresearch_20261120')
import common  # noqa: E402
import lid_curves as lc  # noqa: E402  read-only: curve() and the protocol imports
from models.point_residual_field import PointResidualCore  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', type=Path, nargs='+', required=True); p.add_argument('--name', nargs='+', required=True)
    p.add_argument('--out-dir', type=Path, default=HERE/'lid_curves')
    a = p.parse_args()
    assert len(a.model) == len(a.name)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    cfg, cells = lc.inventory()
    cell = next(c for c in cells if c.key == common.CELL)
    test = lc.load_split(common.DATA, lc.dataset_spec(cell), 'test', representation=cell.representation, mmap_mode='r')
    queries = np.asarray(test.features).reshape(len(test.features), -1)
    train = lc.load_split(common.DATA, lc.dataset_spec(cell), 'train', representation=cell.representation, mmap_mode='r')
    with np.load(common.pilot_dir(0)/'holdout_curve.npz') as z:
        hq = np.asarray(train.features).reshape(len(train.features), -1)[z['query_ids']]
    with np.load(common.pilot_dir(0)/'test_predictions.npz') as z:
        assert np.array_equal(z['query_ids'], np.arange(len(queries))), 'pilot test query order is not 0..n-1'
    res = lc.training.load_checkpoint(common.pilot_dir(0)/'model.pt', device='cuda')
    scales = lc.measurement.model_scales(res.config)
    with np.load(common.pilot_dir(0)/'test_scale_curves.npz') as z:
        stored_scales, stored = z['common_scales'], z['common_prediction']
    assert np.allclose(scales, stored_scales)
    check = a.out_dir/'check_pilot_s0.json'
    if not check.exists():
        t0 = time.time()
        c0 = lc.curve(res, queries, scales)
        err = float(np.abs(c0 - stored).max())
        json.dump(dict(max_abs_diff_vs_stored=err, seconds=time.time() - t0), open(check, 'w'))
        print('pilot seed 0 reproduction: max |diff| =', err, flush=True)
        assert err < 1e-3, err
    for path, name in zip(a.model, a.name):
        ck = torch.load(path, map_location='cpu', weights_only=False)
        core = PointResidualCore(30, 512).cuda().eval()
        core.load_state_dict(ck['ema_state'], strict=True)
        res.model.core = core
        torch.cuda.synchronize(); t0 = time.time()
        c = lc.curve(res, queries, scales)
        torch.cuda.synchronize(); t1 = time.time()
        h = lc.curve(res, hq, scales)
        torch.cuda.synchronize(); t2 = time.time()
        np.savez_compressed(a.out_dir/f'{name}.npz', scales=scales, prediction=c, holdout_prediction=h)
        rec = dict(name=name, model=str(path), test_seconds=t1 - t0, holdout_seconds=t2 - t1, total_seconds=t2 - t0)
        with open(a.out_dir/'timing.jsonl', 'a') as f:
            f.write(json.dumps(rec) + '\n')
        print(json.dumps(rec), flush=True)


if __name__ == '__main__':
    main()
