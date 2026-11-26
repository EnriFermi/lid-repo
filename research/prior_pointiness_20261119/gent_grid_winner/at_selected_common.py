"""Shared pieces of trace_at_selected.py and loss_at_selected.py (quantities at the lambda each model selected).

Selection rules (one row per model and rule in at_selected_table.json):
  full : results_table.json       (collect_results.py; lambda selected over all 29 scales on the 1000 held-out points;
                                    primary readout Full, Response read at the same index; the ball selects by Response)
  lam1 : results_table_lam1.json  (restricted_selection.py --max-lambda 1; the same rule among the 13 scales <= 0.81)
Protocol time of a scale (models.native_gent.NativeGenTFlow.canonical_posterior via models.native_tasks.predict):
lambda is passed unchanged as a float32 tensor (normalised units: predict divides the query by the checkpoint scale and
does not touch lambda), t = 1 / (1 + lambda) in float32, the model is called at (t * x, 999 t).  protocol_t() reproduces
exactly that float32 arithmetic.
"""
from collections import defaultdict
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
TABLE = HERE/'at_selected_table.json'
RULES = {'full': 'results_table.json', 'lam1': 'results_table_lam1.json'}
RULE_NOTE = {'full': 'λ selected among all 29 scales 0.0039–999', 'lam1': 'λ re-selected among the 13 scales ≤ 0.81'}
TASKS = [('spiral', 'spiral (d=1)'), ('uniform', 'uniform (d=20)'), ('exp', 'exp (d=2)'), ('crescent', 'crescent (d=3)'),
         ('gaussian4', 'gaussian4 (d=5)'), ('spaghetti', 'spaghetti (d=1)'), ('sphere4', 'sphere4 (d=5)')]
TASK_OF = {'e1_spiral_pca': 'spiral', 'e2_uniform_pca': 'uniform', 'e6_exp_pca': 'exp', 'e7_crescent_moon_radius3.0': 'crescent',
           'e8_gaussian4_pca': 'gaussian4', 'e8_spaghetti_pca': 'spaghetti', 'e8_sphere4_pca': 'sphere4'}
TASK_DIR = {'spiral': 'e1__e1_spiral_pca__coefficients', 'uniform': 'e2__e2_uniform_pca__coefficients',
            'exp': 'e6__e6_exp_pca__coefficients', 'crescent': 'e7__e7_crescent_moon_radius3.0__coefficients',
            'gaussian4': 'e8__e8_gaussian4_pca__coefficients', 'spaghetti': 'e8__e8_spaghetti_pca__coefficients',
            'sphere4': 'e8__e8_sphere4_pca__coefficients'}
D_TASK = dict(spiral=1, uniform=20, exp=2, crescent=3, gaussian4=5, spaghetti=1, sphere4=5)
NUS = ['2.5', '3', '5', '10', '30', 'inf']
BETAS = ['2', '3', '4', '8']


def protocol_t(lam):
    """float32 t = 1 / (1 + float32(lambda)) and float32 condition 999 t, as in NativeGenTFlow.canonical_posterior."""
    import torch
    lam32 = torch.as_tensor([float(lam)], dtype=torch.float32)
    t = 1/(1+lam32)
    return float(t[0]), float((999*t)[0])


def selection_rows():
    """[(rule, row)] for both rules; row['task'] replaced by the short name, row['src'] = 'b<beta>_n<nu>'."""
    out = []
    for rule, name in RULES.items():
        for r in json.loads((HERE/name).read_text()):
            r = dict(r)
            r['task_long'] = r['task']; r['task'] = TASK_OF[r['task']]; r['src'] = f"b{r['beta']}_n{r['nu']}"
            out.append((rule, r))
    return out


def update_table(new_rows, fields_owner):
    """Merge rows {key=(rule, rel)} into at_selected_table.json: the fields written by `fields_owner` are replaced, other
    fields (written by the other script) are kept."""
    old = json.loads(TABLE.read_text()) if TABLE.exists() else dict(models=[], notes={})
    by = {(r['rule'], r['rel']): r for r in old['models']}
    for r in new_rows:
        k = (r['rule'], r['rel'])
        base = by.get(k, {})
        base = {kk: vv for kk, vv in base.items() if not kk.startswith(fields_owner+'_')}
        base.update(r)
        by[k] = base
    rows = sorted(by.values(), key=lambda r: (r['rule'], r['task'], r['beta'], r['nu'], r['seed']))
    return dict(models=rows, notes=old.get('notes', {}))


def write_table(table):
    TABLE.write_text(json.dumps(table, indent=1, default=float))


def _cell_text(ax, k, i, value, sub, colour):
    ax.text(k, i-0.12, value, ha='center', va='center', fontsize=9, color=colour)
    if sub:
        ax.text(k, i+0.22, sub, ha='center', va='center', fontsize=6.5, color=colour)


def fmt3(v):
    if not np.isfinite(v):
        return '—'
    a = abs(v)
    return f'{v:.3f}' if a < 10 else f'{v:.1f}' if a < 1000 else f'{v:.3g}'


def fmt_sig(v, n=3):
    return f'{v:.{n}g}'


def heatmap(vals, betas, out, title, fmt=fmt3, flags=None, ratio_title='value / value(Gaussian cell), geom. mean over tasks',
            dash_rows=(), sd_fmt='.2g', dpi=130):
    """vals: (task, beta, nu) -> {seed: value}.  7 task panels (rows beta, columns nu; number = mean over seeds, small text
    = seed sd, n when < 3 seeds, '*' when flags[(task, beta, nu)]) + ratio panel: mean / mean of the Gaussian cell (beta 2,
    nu inf) over the common seeds, geometric mean over the tasks that have both (k/7 shown when fewer).  viridis_r: lower
    = lighter.  dash_rows: betas whose row is drawn as '—' (no value by construction).  Returns the ratio matrix."""
    flags = flags or {}
    fig, axes = plt.subplots(2, 4, figsize=(19, 8.8), layout='constrained')
    ratio = defaultdict(list)
    for ax, (task, name) in zip(axes.flat, TASKS):
        M = np.full((len(betas), len(NUS)), np.nan)
        ref = vals.get((task, '2', 'inf'), {})
        for i, b in enumerate(betas):
            for k, n in enumerate(NUS):
                s = vals.get((task, b, n), {})
                if s:
                    M[i, k] = np.mean(list(s.values()))
                    common = [x for x in s if x in ref]
                    if common and np.mean([ref[x] for x in common]) > 0 and M[i, k] > 0:
                        ratio[(b, n)].append(np.log(np.mean([s[x] for x in common])/np.mean([ref[x] for x in common])))
        if np.isnan(M).all():
            ax.text(0.5, 0.5, 'no values', ha='center', va='center', transform=ax.transAxes)
            ax.set_title(name, fontsize=11); continue
        im = ax.imshow(M, cmap='viridis_r', aspect='auto')
        lo, hi = np.nanmin(M), np.nanmax(M)
        for i, b in enumerate(betas):
            for k, n in enumerate(NUS):
                s = vals.get((task, b, n), {})
                if not s or b in dash_rows:
                    ax.text(k, i, '—', ha='center', va='center', fontsize=9, color='0.4'); continue
                c = 'white' if (M[i, k]-lo)/(hi-lo+1e-12) > 0.55 else 'black'
                sd = np.std(list(s.values()), ddof=1) if len(s) > 1 else None
                sub = '' if sd is None else ('±0' if sd <= 1e-9*max(abs(M[i, k]), 1e-300) else f'±{sd:{sd_fmt}}')
                if len(s) < 3:
                    sub += f'  n={len(s)}'
                _cell_text(ax, k, i, fmt(M[i, k])+('*' if flags.get((task, b, n)) else ''), sub, c)
        ax.set_title(name, fontsize=11)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    ax = axes.flat[-1]
    R = np.full((len(betas), len(NUS)), np.nan)
    for i, b in enumerate(betas):
        for k, n in enumerate(NUS):
            if ratio[(b, n)]:
                R[i, k] = np.exp(np.mean(ratio[(b, n)]))
    if np.isfinite(R).any():
        im = ax.imshow(R, cmap='viridis_r', aspect='auto')
        lo, hi = np.nanmin(R), np.nanmax(R)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    for i, b in enumerate(betas):
        for k, n in enumerate(NUS):
            if np.isnan(R[i, k]):
                ax.text(k, i, '—', ha='center', va='center', fontsize=9, color='0.4'); continue
            c = 'white' if (R[i, k]-lo)/(hi-lo+1e-12) > 0.55 else 'black'
            _cell_text(ax, k, i, f'{R[i, k]:.2f}', f'{len(ratio[(b, n)])}/7 tasks' if len(ratio[(b, n)]) < 7 else '', c)
    ax.set_title(ratio_title, fontsize=10)
    for ax in axes.flat:
        ax.set_xticks(range(len(NUS)), [f'ν={n}' if n != 'inf' else 'ν=∞' for n in NUS], fontsize=8)
        ax.set_yticks(range(len(betas)), [f'β={b}' if b != 'inf' else 'ball' for b in betas], fontsize=8)
    fig.suptitle(title, fontsize=10.5)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    print(out, flush=True)
    return R
