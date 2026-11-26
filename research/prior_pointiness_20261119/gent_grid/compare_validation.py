"""Packed rectified_flow cells vs the canonical seed pilot: is the packed trainer statistically equivalent?

For each task and metric (test MAE of Full at the supervised lambda, Response, pointwise Kneedle Full;
last-descent crossings ln lambda(0.9 d), ln lambda(0.1 d) and their width; selected grid index), with
X_s = canonical value for training seed s and Y_s = packed value for the same seed s (same initialisation
and batch order, different corruption noise):
  * Welch t = (mean Y - mean X) / sqrt(var X / n + var Y / n), seeds as independent replicates;
  * paired t = mean(Y_s - X_s) / (sd(Y_s - X_s) / sqrt(n)).
|t| > 2.78 (two-sided 5%, 4 dof for 5 seeds) flags a shift.

  /home/coder/project/lid-repo/.venv/bin/python compare_validation.py
"""
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('analyze', HERE.parent/'seed_pilot/analyze.py')
analyze = importlib.util.module_from_spec(spec); spec.loader.exec_module(analyze)
PILOT = HERE.parent/'seed_pilot/runs/rectified_flow'
PACKED = HERE/'runs_validation_rf/rectified_flow'
METRICS = ['full_mae', 'response_mae', 'kneedle_full_mae', 'ln_lambda_09', 'ln_lambda_01', 'width', 'selected_index']


def load(root, cell):
    out = {}
    for f in sorted(root.glob(f'seed*/{cell}/complete.json')):
        out[int(f.parent.parent.name[4:])] = analyze.read_cell(f.parent)
    return out


def main():
    report, flags = {}, 0
    print(f"{'task':30s} {'metric':16s} {'canonical m±sd':>16s} {'packed m±sd':>16s} {'Welch t':>8s} {'paired t':>8s} n")
    for cell in analyze.CELLS:
        x, y = load(PILOT, cell), load(PACKED, cell)
        seeds = sorted(set(x) & set(y))
        if len(seeds) < 2:
            continue
        report[cell] = {}
        for m in METRICS:
            a = np.array([x[s][m] for s in seeds], float); b = np.array([y[s][m] for s in seeds], float)
            ok = np.isfinite(a) & np.isfinite(b); a, b = a[ok], b[ok]; n = len(a)
            if n < 2:
                continue
            se = math.sqrt(a.var(ddof=1)/n+b.var(ddof=1)/n)
            welch = (b.mean()-a.mean())/se if se > 0 else 0.
            d = b-a
            paired = d.mean()/(d.std(ddof=1)/math.sqrt(n)) if d.std(ddof=1) > 0 else 0.
            flags += abs(welch) > 2.78
            report[cell][m] = dict(n=n, canonical=a.tolist(), packed=b.tolist(), welch_t=welch, paired_t=paired)
            print(f"{cell[:30]:30s} {m:16s} {a.mean():7.3f}±{a.std(ddof=1):<7.3f} {b.mean():7.3f}±{b.std(ddof=1):<7.3f} "
                  f"{welch:8.2f} {paired:8.2f} {n}")
    (HERE/'validation_comparison.json').write_text(json.dumps(report, indent=1))
    total = sum(len(v) for v in report.values())
    print(f'|Welch t| > 2.78 in {flags} of {total} task-metric pairs (about {0.05*total:.1f} expected by chance)')


if __name__ == '__main__':
    main()
