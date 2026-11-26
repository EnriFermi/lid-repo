"""Noise components that can be measured from the existing single-seed benchmark cells (no training).

For rectified_flow and t_flowmatching on the seven coefficient tasks of the paper table:
  1. test-sampling noise: bootstrap over the 1000 test points of the MAE at the selected lambda;
  2. selection noise: bootstrap over the 1000 holdout points, re-select lambda by minimum holdout MAE
     (supervised rule, same 29-point grid), report the spread of the resulting test MAE;
  3. grid sensitivity: test MAE at the selected lambda index -1 / +1.
Seed-to-seed (training) noise cannot be measured from one seed; see README.
Run: /home/coder/project/lid-repo/.venv/bin/python existing_noise.py
"""
import json
from pathlib import Path
import numpy as np

CELLS = Path('/home/coder/project/lid-repo/paper/notes/results_refresh_20260918/archive/'
             'intrinsic-dimensionality-estimation-experiment/runs/lerobot_research_native_20260913_c227b69/cells')
TASKS = [('e1__e1_spiral_pca', 'Spiral'), ('e2__e2_uniform_pca', 'Uniform'), ('e6__e6_exp_pca', 'Funnel'),
         ('e7__e7_crescent_moon_radius3.0', 'Moon'), ('e8__e8_gaussian4_pca', 'Gaussians'),
         ('e8__e8_spaghetti_pca', 'Spaghetti'), ('e8__e8_sphere4_pca', 'Spheres')]
rng = np.random.default_rng(0)
B = 2000
rows = []
for variant in ('rectified_flow', 't_flowmatching'):
    for task, name in TASKS:
        d = CELLS/variant/f'{task}__coefficients'
        rec = json.loads((d/'complete.json').read_text())
        hold = np.load(d/'holdout_curve.npz'); test = np.load(d/'test_scale_curves.npz')
        tp = np.load(d/'test_predictions.npz')
        scales = test['common_scales']; y = tp['target']
        sel = int(np.argmin(abs(scales - rec['selected_lambda'])))
        H = np.abs(hold['prediction'] - hold['target'][:, None])          # holdout abs errors, 1000 x 29
        for readout, key in (('full', 'common_prediction'), ('response', 'common_response')):
            T = np.abs(test[key] - y[:, None])                              # test abs errors, 1000 x 29
            mae = T[:, sel].mean()
            boot_test = np.array([T[rng.integers(0, len(y), len(y)), sel].mean() for _ in range(B)])
            # selection uses the Full holdout curve (as in the protocol); response is read at the same lambda
            picks = np.array([np.nanargmin(np.nanmean(H[rng.integers(0, len(H), len(H))], 0)) for _ in range(B)])
            boot_sel = T[:, picks].mean(0)
            truth = abs(y.mean())
            row = dict(variant=variant, task=name, readout=readout, mae=float(mae), rel_mae=float(mae/truth),
                       test_ci=[float(x) for x in np.quantile(boot_test, [.025, .975])],
                       sel_ci=[float(x) for x in np.quantile(boot_sel, [.025, .975])],
                       sel_unique=int(len(np.unique(picks))),
                       mae_prev=float(T[:, max(sel-1, 0)].mean()), mae_next=float(T[:, min(sel+1, 28)].mean()),
                       archive_mae=float(rec['metrics'][readout]['mae']))
            rows.append(row)
            print(f"{variant[:14]:14s} {name:9s} {readout:8s} MAE {mae:.3f} (archive {row['archive_mae']:.3f}) "
                  f"test-CI [{row['test_ci'][0]:.3f},{row['test_ci'][1]:.3f}]  selection-CI "
                  f"[{row['sel_ci'][0]:.3f},{row['sel_ci'][1]:.3f}] ({row['sel_unique']} lambdas)  "
                  f"neighbours {row['mae_prev']:.3f}/{row['mae_next']:.3f}")
json.dump(rows, open(Path(__file__).with_suffix('.json'), 'w'), indent=1)
