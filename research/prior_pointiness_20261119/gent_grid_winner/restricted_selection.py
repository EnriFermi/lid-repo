"""Re-select lambda with an upper limit and write results_table_lam<max>.json (same schema as results_table.json).

For every complete cell: candidates = the common-grid scales with lambda <= --max-lambda (default 1: the 13 scales
0.0039 ... 0.81 of the 29); selected index = argmin over candidates of the held-out MAE
(1/1000) sum_i |prediction(x_i, lambda) - d| on the held-out source-train points (holdout_curve.npz; prediction = the
primary readout: Full, Response for the ball), ties -> smallest lambda within 1e-12 (the protocol rule). Test MAE at that
index: Full from test_scale_curves.npz common_prediction, Response from common_response at the same index (protocol rule
reuse_full_indices). Check: for models whose original choice already satisfies the limit, index and both test MAEs
must equal the receipt.

  python -B restricted_selection.py --max-lambda 1
"""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(); p.add_argument('--max-lambda', type=float, default=1.0)
    a = p.parse_args()
    rows = json.loads((HERE/'results_table.json').read_text())
    out, checked, changed = [], 0, 0
    for r in rows:
        d = HERE/'runs'/r['rel']
        c = json.loads((d/'complete.json').read_text())
        h, s, t = np.load(d/'holdout_curve.npz'), np.load(d/'test_scale_curves.npz'), np.load(d/'test_predictions.npz')
        lam = s['common_scales']
        assert np.allclose(h['scales'], lam)
        mae_h = np.abs(h['prediction'].astype(np.float64)-h['target'][:, None]).mean(0)
        cand = np.flatnonzero(lam <= a.max_lambda)
        best = mae_h[cand].min()
        k = int(cand[np.flatnonzero(mae_h[cand] <= best+1e-12)[0]])
        target = t['target'].astype(np.float64)
        full = None if r['full_mae'] is None else float(np.abs(s['common_prediction'][:, k]-target).mean())
        resp = float(np.abs(s['common_response'][:, k]-target).mean())
        if r['selected_lambda'] <= a.max_lambda:
            checked += 1
            assert k == r['selected_index'], (r['rel'], k, r['selected_index'])
            assert abs(resp-r['response_mae']) < 1e-6 and (full is None or abs(full-r['full_mae']) < 1e-6), r['rel']
        else:
            changed += 1
        out.append(dict(r, full_mae=full, response_mae=resp, selected_index=k, selected_lambda=float(lam[k]),
                        max_lambda=a.max_lambda, original_index=r['selected_index']))
    tag = f'{a.max_lambda:g}'
    (HERE/f'results_table_lam{tag}.json').write_text(json.dumps(out, indent=1))
    print(f'{len(out)} models; {checked} already within lambda <= {tag} reproduce the receipt exactly; {changed} re-selected; '
          f'candidates {len(np.flatnonzero(lam <= a.max_lambda))} scales up to {lam[lam <= a.max_lambda].max():.4f}')


if __name__ == '__main__':
    main()
