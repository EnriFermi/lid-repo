"""Seed spread of test MAE when the supervised holdout selection may only pick lambda <= LAMBDA_MAX,
per seed or with one lambda per task shared by all seeds (argmin of the seed-mean holdout MAE).

Per task and seed (runs/rectified_flow/seed*/<cell>): holdout MAE(lambda) = mean over the 1000 holdout points of
|Full_i(lambda) - d_i| on the saved 29-point grid (holdout_curve.npz); the selected index is the argmin (ties within
1e-12 -> smaller lambda), as in the benchmark protocol. Unrestricted selection is replayed and must reproduce the
recorded index and test MAE. Restricted selection uses only grid points with lambda <= LAMBDA_MAX; test Full and
Response MAE (mean over 1000 test points of |readout_i - d_i|) are read at that lambda from test_scale_curves.npz.
"at_cap" = the restricted choice is the largest allowed lambda (holdout would prefer a larger one).
Kneedle (pointwise, own grid) is not affected and not recomputed.

  /home/coder/project/lid-repo/.venv/bin/python restricted_selection.py [--lambda-max 1.0]
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE/'runs/rectified_flow'
CELLS = [('e1__e1_spiral_pca__coefficients', 'spiral'), ('e2__e2_uniform_pca__coefficients', 'uniform'),
         ('e6__e6_exp_pca__coefficients', 'exp'), ('e7__e7_crescent_moon_radius3.0__coefficients', 'crescent'),
         ('e8__e8_gaussian4_pca__coefficients', 'gaussian4'), ('e8__e8_spaghetti_pca__coefficients', 'spaghetti'),
         ('e8__e8_sphere4_pca__coefficients', 'sphere4')]


def select(holdout_mae, allowed):
    idx = np.flatnonzero(allowed)
    best = holdout_mae[idx].min()
    return int(idx[np.flatnonzero(holdout_mae[idx] <= best+1e-12)[0]])


def stats(v):
    v = np.asarray(v, float)
    m, sd = v.mean(), v.std(ddof=1)
    return dict(mean=float(m), sd=float(sd), cv=float(sd/m), seeds_needed_10pct=math.ceil((1.96*sd/(.1*m))**2))


def main():
    p = argparse.ArgumentParser(); p.add_argument('--lambda-max', type=float, default=1.0)
    a = p.parse_args()
    report = {}
    for cell, name in CELLS:
        rows, curves = {}, {}
        for run in sorted(RUNS.glob(f'seed*/{cell}')):
            c = json.loads((run/'complete.json').read_text())
            with np.load(run/'holdout_curve.npz') as z:
                lam, hp, ht = z['scales'], z['prediction'], z['target']
            with np.load(run/'test_scale_curves.npz') as z:
                assert np.allclose(z['common_scales'], lam)
                tf, tr = z['common_prediction'], z['common_response']
            with np.load(run/'test_predictions.npz') as z:
                tt = z['target']
            hmae = np.abs(hp-ht[:, None]).mean(0)
            fmae, rmae = np.abs(tf-tt[:, None]).mean(0), np.abs(tr-tt[:, None]).mean(0)
            i0 = select(hmae, np.ones_like(lam, bool))
            assert i0 == c['selection']['selected_index'], (run, i0, c['selection']['selected_index'])
            assert abs(fmae[i0]-c['metrics']['full']['mae']) < 1e-5, (run, fmae[i0], c['metrics']['full']['mae'])
            allowed = lam <= a.lambda_max*(1+1e-9)
            i1 = select(hmae, allowed)
            curves[int(run.parent.name[4:])] = (hmae, fmae, rmae)
            rows[int(run.parent.name[4:])] = dict(
                free=dict(index=i0, lam=float(lam[i0]), full=float(fmae[i0]), response=float(rmae[i0])),
                capped=dict(index=i1, lam=float(lam[i1]), full=float(fmae[i1]), response=float(rmae[i1]),
                            at_cap=bool(i1 == np.flatnonzero(allowed)[-1]), at_bottom=bool(i1 == 0)))
        pooled = {}
        for mode, ok in (('free', np.ones_like(lam, bool)), ('capped', lam <= a.lambda_max*(1+1e-9))):
            j = select(np.mean([c_[0] for c_ in curves.values()], 0), ok)   # one lambda: argmin of the seed-mean holdout MAE
            pooled[mode] = dict(index=j, lam=float(lam[j]),
                                full={s_: float(c_[1][j]) for s_, c_ in curves.items()},
                                response={s_: float(c_[2][j]) for s_, c_ in curves.items()})
            pooled[mode]['full_stats'] = stats(list(pooled[mode]['full'].values()))
            pooled[mode]['response_stats'] = stats(list(pooled[mode]['response'].values()))
        report[cell] = dict(name=name, seeds=rows, pooled=pooled, **{
            f'{mode}_{k}': stats([r[mode][k] for r in rows.values()]) for mode in ('free', 'capped') for k in ('full', 'response')})
    print_pooled(report)
    (HERE/f'restricted_selection_lmax{a.lambda_max:g}.json').write_text(json.dumps(report, indent=1))
    lam_allowed = lam[lam <= a.lambda_max*(1+1e-9)]
    print(f"allowed grid: {lam_allowed.size} of {lam.size} points, lambda in [{lam_allowed[0]:.4f}, {lam_allowed[-1]:.4f}]")
    for cell, e in report.items():
        f0, f1, r0, r1 = e['free_full'], e['capped_full'], e['free_response'], e['capped_response']
        s = e['seeds']
        print(f"{e['name']:10s} Full  free {f0['mean']:.3f}±{f0['sd']:.3f} (cv {f0['cv']:.0%})  capped {f1['mean']:.3f}±{f1['sd']:.3f} (cv {f1['cv']:.0%}) | "
              f"Resp free {r0['mean']:.3f}±{r0['sd']:.3f}  capped {r1['mean']:.3f}±{r1['sd']:.3f}")
        print(f"{'':10s} per seed Full free/capped: " + ", ".join(f"{s[k]['free']['full']:.3f}/{s[k]['capped']['full']:.3f}" for k in sorted(s))
              + "   idx free->capped: " + ", ".join(f"{s[k]['free']['index']}->{s[k]['capped']['index']}{'*' if s[k]['capped']['at_cap'] else ''}" for k in sorted(s)))


def print_pooled(report):
    print("\none lambda per task = argmin of the seed-mean holdout MAE")
    for cell, e in report.items():
        out = []
        for mode in ('free', 'capped'):
            q = e['pooled'][mode]; f = q['full_stats']
            out.append(f"{mode}: lam {q['lam']:.3f} (idx {q['index']}) Full {f['mean']:.3f}±{f['sd']:.3f} (cv {f['cv']:.0%}) ["
                       + ", ".join(f"{v:.3f}" for v in q['full'].values()) + "]")
        print(f"{e['name']:10s} " + " | ".join(out))


if __name__ == '__main__':
    main()
