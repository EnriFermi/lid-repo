"""Seed noise of the rectified_flow coefficient cells: metrics, curves, required number of seeds.

For every task and every completed seed (runs/rectified_flow/seed*/<cell>/complete.json):
  * test MAE of Full at the supervised holdout-selected lambda, Response at the same lambda,
    pointwise Kneedle Full / Response (automatic metrics), and the selected grid index;
  * the test-mean Full curve m(lambda) = mean_i Full_i(lambda) over the 1000 test points, its per-lambda
    seed spread, and the last descent: ln lambda where m falls through 0.9 d and 0.1 d for the last time
    (log-linear interpolation; d = the task's constant LID), and the width ln lambda(0.1 d) - ln lambda(0.9 d).
Seed statistics: mean, sample sd (ddof 1) over seeds, and seeds needed for a 95% CI half-width h,
n = (1.96 sd / h)^2, at h = 10% of the mean (metrics) and h = 0.1 in ln lambda (crossings, widths).
The archived seed-0 cell (older protocol hash, same recipe) is printed next to the local seed 0.

  /home/coder/project/lid-repo/.venv/bin/python analyze.py            # writes seed_noise.json
  /home/coder/project/lid-repo/.venv/bin/python analyze.py --runs <dir>/rectified_flow --out <file>
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE/'runs/rectified_flow'
ARCHIVE = (HERE.parents[1]/'results_refresh_20260918/archive/intrinsic-dimensionality-estimation-experiment/runs/'
           'lerobot_research_native_20260913_c227b69/cells/rectified_flow')
CELLS = ['e1__e1_spiral_pca__coefficients', 'e2__e2_uniform_pca__coefficients', 'e6__e6_exp_pca__coefficients',
         'e7__e7_crescent_moon_radius3.0__coefficients', 'e8__e8_gaussian4_pca__coefficients',
         'e8__e8_spaghetti_pca__coefficients', 'e8__e8_sphere4_pca__coefficients']


def last_crossing(log_scale, curve, level):
    """ln lambda of the last downward crossing of `level` (curve above before, below after); nan if none."""
    above = curve >= level
    idx = [i for i in range(len(curve)-1) if above[i] and not above[i+1]]
    if not idx:
        return math.nan
    i = idx[-1]
    w = (curve[i]-level)/(curve[i]-curve[i+1])
    return float(log_scale[i]+w*(log_scale[i+1]-log_scale[i]))


def read_cell(d):
    c = json.loads((d/'complete.json').read_text())
    with np.load(d/'test_scale_curves.npz') as z:
        scales, full, resp = z['common_scales'], z['common_prediction'], z['common_response']
    with np.load(d/'test_predictions.npz') as z:
        target = z['target']
    lid = float(np.unique(target)[0]) if len(np.unique(target)) == 1 else math.nan
    ls, m = np.log(scales), full.mean(0)
    hi, lo = last_crossing(ls, m, .9*lid), last_crossing(ls, m, .1*lid)
    return dict(
        full_mae=c['metrics']['full']['mae'], response_mae=c['metrics']['response']['mae'],
        kneedle_full_mae=c['automatic_metrics']['mae'], kneedle_response_mae=c['automatic_metrics']['response']['mae'],
        selected_index=int(np.argmin(abs(scales-c['selected_lambda']))), best_step=c['best_step'],
        train_minutes=c['train_seconds']/60, lid=lid, ambient=full.shape[1] and c['resolved']['geometry']['ambient_dim'],
        ln_lambda_09=hi, ln_lambda_01=lo, width=lo-hi, mean_curve=m.tolist(), ln_scales=ls.tolist())


def stats(values, h):
    v = np.asarray([x for x in values if np.isfinite(x)], dtype=float)
    if len(v) < 2:
        return dict(n=len(v), mean=float(v.mean()) if len(v) else math.nan, sd=math.nan, seeds_needed=math.nan)
    sd = float(v.std(ddof=1))
    half = h(float(v.mean()))
    return dict(n=len(v), mean=float(v.mean()), sd=sd, cv=sd/abs(v.mean()) if v.mean() else math.nan,
                seeds_needed=math.ceil((1.96*sd/half)**2) if half > 0 else math.nan)


def main():
    global RUNS
    p = argparse.ArgumentParser()
    p.add_argument('--runs', type=Path, default=RUNS); p.add_argument('--out', type=Path, default=HERE/'seed_noise.json')
    a = p.parse_args()
    RUNS = a.runs
    report = {}
    metric_keys = ['full_mae', 'response_mae', 'kneedle_full_mae', 'kneedle_response_mae']
    curve_keys = ['ln_lambda_09', 'ln_lambda_01', 'width']
    for cell in CELLS:
        seeds = sorted(RUNS.glob(f'seed*/{cell}/complete.json'))
        rows = {int(p.parent.parent.name[4:]): read_cell(p.parent) for p in seeds}
        if not rows:
            continue
        archive = read_cell(ARCHIVE/cell) if (ARCHIVE/cell/'complete.json').is_file() else None
        curves = np.asarray([r['mean_curve'] for r in rows.values()])
        entry = dict(seeds=sorted(rows), lid=next(iter(rows.values()))['lid'],
                     ambient=next(iter(rows.values()))['ambient'],
                     per_seed={s: {k: r[k] for k in metric_keys+curve_keys+['selected_index', 'best_step', 'train_minutes']}
                               for s, r in rows.items()},
                     archive_seed0=None if archive is None else {k: archive[k] for k in metric_keys+curve_keys+['selected_index']},
                     curve_sd_max_over_lambda=float(curves.std(0, ddof=1).max()) if len(curves) > 1 else math.nan,
                     curve_sd_max_relative_to_lid=float(curves.std(0, ddof=1).max()/entry_lid(rows)) if len(curves) > 1 else math.nan)
        for k in metric_keys:
            entry[k] = stats([r[k] for r in rows.values()], lambda m: .1*m)
        for k in curve_keys:
            entry[k] = stats([r[k] for r in rows.values()], lambda m: .1)
        entry['selected_index_spread'] = sorted(r['selected_index'] for r in rows.values())
        report[cell] = entry
    a.out.write_text(json.dumps(report, indent=1))
    head = f"{'task':38s} {'n':>2s} {'d':>4s} | {'Full MAE m±sd':>15s} {'need':>4s} | {'Resp MAE m±sd':>15s} {'need':>4s} | " \
           f"{'Kneedle MAE m±sd':>16s} {'need':>4s} | {'width m±sd':>12s} {'need':>4s} | sel idx | archive s0 Full/width"
    print(head)
    for cell, e in report.items():
        f, r, k, w = e['full_mae'], e['response_mae'], e['kneedle_full_mae'], e['width']
        a = e['archive_seed0']
        print(f"{cell[:38]:38s} {f['n']:2d} {e['lid']:4.0f} | {f['mean']:7.3f}±{f['sd']:<7.3f} {f['seeds_needed']:>4} | "
              f"{r['mean']:7.3f}±{r['sd']:<7.3f} {r['seeds_needed']:>4} | {k['mean']:8.3f}±{k['sd']:<7.3f} {k['seeds_needed']:>4} | "
              f"{w['mean']:5.2f}±{w['sd']:<6.2f} {w['seeds_needed']:>4} | {e['selected_index_spread']} | "
              + ('-' if a is None else f"{a['full_mae']:.3f}/{a['width']:.2f}"))


def entry_lid(rows):
    return next(iter(rows.values()))['lid']


if __name__ == '__main__':
    main()
