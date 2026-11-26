"""Inputs of the in-training Jacobian-trace log: ref/trace_reference.npz.

Per task (key = cell key with '/' -> '__'):
  <key>__x    (256, 30) raw test features, rows 0..255 of the test split (= protocol test order: fair_campaign.run uses
              query_ids = arange(n_test); checked against the seed-0 pilot test_predictions.npz query_ids);
  <key>__lam  (29,) protocol lambdas (measurement.model_scales of the generalized-t config; checked equal to the
              exact reference grid and to the pilot test_scale_curves.npz common_scales);
  <key>__Tref (256, 29) exact Response (tr of the Jacobian of E[X | X + lam Z = y], Z ~ N(0, I)) at those rows, from
              seed_pilot/exact_reference.npz (rows = pilot test query order = 0..999), for the Gaussian cells only.

  /home/coder/project/lid-repo/.venv/bin/python -B prep_reference.py
"""
import argparse
import dataclasses
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
MAIN = Path('/home/coder/project/lid-repo')
CODE = MAIN/'worktrees/lid-gent-flow-20261120'
DATA = MAIN/'data/lid_benchmarks_exact/benchmarks'
PILOT = MAIN/'paper/notes/prior_pointiness_20261119/seed_pilot'
NAMES = {'e1/e1_spiral_pca/coefficients': 'spiral', 'e2/e2_uniform_pca/coefficients': 'uniform',
         'e6/e6_exp_pca/coefficients': 'exp', 'e7/e7_crescent_moon_radius3.0/coefficients': 'crescent',
         'e8/e8_gaussian4_pca/coefficients': 'gaussian4', 'e8/e8_spaghetti_pca/coefficients': 'spaghetti',
         'e8/e8_sphere4_pca/coefficients': 'sphere4'}
N_POINTS = 256


def main():
    p = argparse.ArgumentParser(); p.add_argument('--out', type=Path, default=HERE/'ref/trace_reference.npz')
    a = p.parse_args()
    sys.path.insert(0, str(CODE))
    from experiments import fair_campaign as fc, fair_measurements as measurement
    from experiments.fair_protocol import geometry
    from datasets.registry import load_split
    cfg, cells = fc.inventory()
    exact = np.load(PILOT/'exact_reference.npz')
    out, record = {}, {}
    for key, name in NAMES.items():
        cell = next(c for c in cells if c.key == key)
        spec = fc.dataset_spec(cell)
        test = load_split(DATA, spec, 'test', representation=cell.representation, mmap_mode='r')
        feats = np.asarray(test.features).reshape(len(test.features), -1)
        pdir = PILOT/'runs/rectified_flow/seed0'/key.replace('/', '__')
        with np.load(pdir/'test_predictions.npz') as z:
            assert np.array_equal(z['query_ids'], np.arange(len(feats))), key
        with np.load(pdir/'test_scale_curves.npz') as z:
            pilot_lam = z['common_scales']
        geo = geometry(cell.dataset, cell.representation, spec.expected_shapes[cell.representation])
        config, _ = fc.resolve('rectified_flow', geo, rank=geo['ambient_dim'], device='cuda')
        config = dataclasses.replace(config, native_variant='gent_flowmatching', gent_beta='2', gent_nu='inf')
        lam = measurement.model_scales(config)
        assert np.array_equal(lam, pilot_lam) and np.array_equal(lam, exact[f'{name}__lam']), key
        tref = exact[f'{name}__Tref']
        assert tref.shape == (len(feats), len(lam)), (key, tref.shape)
        tag = key.replace('/', '__')
        out[f'{tag}__x'] = np.ascontiguousarray(feats[:N_POINTS])
        out[f'{tag}__lam'] = lam
        out[f'{tag}__Tref'] = tref[:N_POINTS]
        record[key] = dict(reference_label=name, n=N_POINTS, x_dtype=str(feats.dtype),
                           x_sha256=hashlib.sha256(out[f'{tag}__x'].tobytes()).hexdigest(),
                           lam_min=float(lam[0]), lam_max=float(lam[-1]))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, **out)
    (a.out.with_suffix('.json')).write_text(json.dumps(dict(source=str(PILOT/'exact_reference.npz'), cells=record), indent=1,
                                                      ensure_ascii=False))
    print(json.dumps(record, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
