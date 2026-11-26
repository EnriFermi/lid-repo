"""Protocol scale selection on the Full LID curves and the resulting test MAE, for the pilot checkpoints and our models.

Selection = experiments.fair_measurements.supervised_common_selection (the protocol's rule: lambda on the 29-point
model grid minimising the holdout MAE, MAE = mean over the 1000 holdout points of |Full - 1|). Test MAE = mean over the
1000 test points of |Full(lambda*) - 1|. Check: for the pilot checkpoints this must reproduce complete.json.

  .venv/bin/python -B paper/notes/spiral_autoresearch_20261120/lid_select.py
"""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from experiments import fair_measurements as measurement  # noqa: E402

D = common.HERE/'results'/'lid_curves'


def select(hcurve, tcurve, scales):
    r = measurement.supervised_common_selection(hcurve, scales, np.ones(len(hcurve)), expected_grid=scales)
    i = int(np.argmin(abs(scales - r['selected_lambda'])))
    return float(scales[i]), float(np.abs(tcurve[:, i] - 1).mean()), float(np.abs(tcurve - 1).mean(0).min())


def main():
    rows = {}
    for s in range(5):
        with np.load(common.pilot_dir(s)/'holdout_curve.npz') as z:
            h, scales = z['prediction'], z['scales']
        with np.load(common.pilot_dir(s)/'test_scale_curves.npz') as z:
            t = z['common_prediction']
        lam, mae, best = select(h, t, scales)
        c = json.load(open(common.pilot_dir(s)/'complete.json'))
        assert abs(lam - c['selected_lambda']) < 1e-9 and abs(mae - c['metrics']['full']['mae']) < 1e-5, (lam, mae)
        rows[f'pilot_s{s}_selected'] = (lam, mae, best)
    for p in sorted(D.glob('*.npz')):
        z = np.load(p)
        if 'holdout_prediction' not in z.files:
            continue
        rows[p.stem] = select(z['holdout_prediction'], z['prediction'], z['scales'])
    out = {k: dict(selected_lambda=v[0], test_mae=v[1], test_mae_best_lambda=v[2]) for k, v in rows.items()}
    json.dump(out, open(common.HERE/'results'/'lid_selection.json', 'w'), indent=1)
    for k, v in rows.items():
        print(f'{k:28s} lambda* {v[0]:8.4f}  test MAE {v[1]:.3f}   (best possible on the grid {v[2]:.3f})')


if __name__ == '__main__':
    main()
