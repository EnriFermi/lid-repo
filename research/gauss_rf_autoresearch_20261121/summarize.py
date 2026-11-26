"""Collect all trained variants: selection-set curve scores against the FINAL references, aggregates, guard.

References (selection set, 256 holdout rows): spiral, spaghetti, crescent from results/reference_v2.npz (corrected
quadrature, see selection_reference_v2.py); uniform, gaussian4, sphere4, exp from results/selection_reference.npz
(seed_pilot code; closed forms). Same on the test split (first 256 test rows) for the final confirmation.

Score per (model, task): eT = mean |T - Tref|, eF = mean |F - Fref| over 256 points x 29 lambdas (+ lam <= 1 / > 1).
Aggregate of a variant: geometric mean over the 7 tasks x {T, F} of (variant score / baseline score), baseline score
= mean over the 3 grid seeds (b2_ninf, 70k). 'paired' = the same ratio against the grid seed with the same seed (same
initialisation and draws). Variant score with several seeds = mean over its seeds.
  python -B summarize.py [--packs a,b] [--json out]
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import common as C

SHORTS = [s for _, _, s in C.TASKS]
NAME = {s: n for _, n, s in C.TASKS}


def references(split='sel'):
    sel = np.load(C.HERE/'results/selection_reference.npz')
    v2 = np.load(C.HERE/'results/reference_v2.npz')
    ex = np.load(C.PILOT/'exact_reference.npz')
    out = {}
    for s in SHORTS:
        n = NAME[s]
        lam = sel[f'{n}__lam']
        if f'{s}__{split}__T' in v2.files:
            T, F = v2[f'{s}__{split}__T'], v2[f'{s}__{split}__F']
        elif split == 'sel':
            T, F = sel[f'{n}__Tref'], sel[f'{n}__Fref']
        else:
            T, F = ex[f'{n}__Tref'][:256], ex[f'{n}__Fref'][:256]
        out[s] = (np.asarray(T), np.asarray(F), np.asarray(lam))
    return out


def task_score(T, F, ref):
    Tr, Fr, lam = ref
    return C.score(T, F, Tr, Fr, lam)


def baseline_scores(refs):
    b = np.load(C.HERE/'results/baseline_curves.npz')
    out = {}
    for s in SHORTS:
        for seed in range(3):
            out[(s, seed)] = task_score(b[f'{s}__s{seed}__T'], b[f'{s}__s{seed}__F'], refs[s])
            out[(s, seed)]['lv'] = float(b[f'{s}__s{seed}__lv'].mean()); out[(s, seed)]['ls'] = float(b[f'{s}__s{seed}__ls'].mean())
    return out


def collect(packs=None):
    rows = []
    for rj in sorted(C.HERE.glob('runs/*/*/result.json')):
        pack = rj.parent.parent.name
        if packs and pack not in packs:
            continue
        r = json.loads(rj.read_text())
        if not (rj.parent/'selection.npz').is_file():
            continue
        z = np.load(rj.parent/'selection.npz')
        r.update(pack=pack, T_curve=z['T'], F_curve=z['F'], lv_pts=z['lv'], ls_pts=z['ls'])
        rows.append(r)
    return rows


def seed_sd(curves):
    """mean over points and lambdas of the across-seed sd of the curve (n_seeds >= 2)."""
    if len(curves) < 2:
        return None
    return float(np.std(np.stack(curves), axis=0, ddof=1).mean())


def main():
    p = argparse.ArgumentParser(); p.add_argument('--packs', default=''); p.add_argument('--json', default='results/summary.json')
    a = p.parse_args()
    refs = references('sel')
    base = baseline_scores(refs)
    bmean = {s: {k: np.mean([base[(s, sd)][k] for sd in range(3)]) for k in ('T', 'F', 'T_lo', 'T_hi', 'F_lo', 'F_hi', 'lv', 'ls')}
             for s in SHORTS}
    bl = np.load(C.HERE/'results/baseline_curves.npz')
    bsd = {s: (seed_sd([bl[f'{s}__s{sd}__T'] for sd in range(3)]), seed_sd([bl[f'{s}__s{sd}__F'] for sd in range(3)]))
           for s in SHORTS}
    rows = collect(set(a.packs.split(',')) if a.packs else None)
    groups = defaultdict(list)
    for r in rows:
        groups[(r['pack'], r['variant'])].append(r)
    table = []
    print(f"{'pack/variant':38s} n  " + ' '.join(f'{s[:7]:>13s}' for s in SHORTS) + '   aggT   aggF  agg  paired  dlv%   dls%')
    print(f"{'BASELINE grid (3 seeds) T/F':38s} 3  " + ' '.join(f"{bmean[s]['T']:6.3f}/{bmean[s]['F']:6.3f}" for s in SHORTS))
    for (pack, var), rs in sorted(groups.items()):
        by_task = defaultdict(list)
        for r in rs:
            by_task[r['task']].append(r)
        if set(by_task) != set(SHORTS):
            continue
        per, paired, dlv, dls = {}, [], [], []
        for s in SHORTS:
            sc = [task_score(r['T_curve'], r['F_curve'], refs[s]) for r in by_task[s]]
            per[s] = {k: float(np.mean([x[k] for x in sc])) for k in sc[0]}
            per[s]['n'] = len(sc)
            per[s]['seed_sd_T'] = seed_sd([r['T_curve'] for r in by_task[s]])
            per[s]['seed_sd_F'] = seed_sd([r['F_curve'] for r in by_task[s]])
            per[s]['lv'] = float(np.mean([r['lv_pts'].mean() for r in by_task[s]]))
            per[s]['ls'] = float(np.mean([r['ls_pts'].mean() for r in by_task[s]]))
            for r, x in zip(by_task[s], sc):
                if r['seed'] < 3:
                    b = base[(s, r['seed'])]
                    paired += [x['T']/b['T'], x['F']/b['F']]
                    bz = np.load(C.HERE/'results/baseline_curves.npz')
                    dlv.append(float((r['lv_pts']-bz[f"{s}__s{r['seed']}__lv"]).mean()/bz[f"{s}__s{r['seed']}__lv"].mean()))
                    dls.append(float((r['ls_pts']-bz[f"{s}__s{r['seed']}__ls"]).mean()/bz[f"{s}__s{r['seed']}__ls"].mean()))
        aggT = float(np.exp(np.mean([np.log(per[s]['T']/bmean[s]['T']) for s in SHORTS])))
        aggF = float(np.exp(np.mean([np.log(per[s]['F']/bmean[s]['F']) for s in SHORTS])))
        agg = float(np.sqrt(aggT*aggF))
        agg_lo = float(np.exp(np.mean([np.log(per[s][k+'_lo']/bmean[s][k+'_lo']) for s in SHORTS for k in 'TF'])))
        agg_hi = float(np.exp(np.mean([np.log(per[s][k+'_hi']/bmean[s][k+'_hi']) for s in SHORTS for k in 'TF'])))
        pr = float(np.exp(np.mean(np.log(paired)))) if paired else None
        r0 = rs[0]
        row = dict(pack=pack, variant=var, n_seeds=max(per[s]['n'] for s in SHORTS), recipe=r0['recipe'], params=r0['params'],
                   K=r0['K'], steps=r0['recipe']['steps'], batch=r0['recipe']['batch'],
                   gpu_s_per_model_packed=r0['gpu_seconds_per_model_packed'], per_task=per, aggT=aggT, aggF=aggF, agg=agg,
                   agg_lo=agg_lo, agg_hi=agg_hi, paired=pr, dlv_rel=float(np.mean(dlv)) if dlv else None,
                   dls_rel=float(np.mean(dls)) if dls else None,
                   spike_max=max((r.get('spike_ratio') or 0) for r in rs))
        table.append(row)
        print(f"{pack[:24]+'/'+var:38s} {row['n_seeds']}  " + ' '.join(f"{per[s]['T']:6.3f}/{per[s]['F']:6.3f}" for s in SHORTS)
              + f"  {aggT:5.3f}  {aggF:5.3f}  {agg:5.3f}  {pr if pr is None else round(pr, 3)}  "
              + (f"{100*row['dlv_rel']:+.2f}  {100*row['dls_rel']:+.2f}" if dlv else '') + f"  lo {agg_lo:.3f} hi {agg_hi:.3f}"
              + f"  gpu-s/model {row['gpu_s_per_model_packed']:.0f}  spike {row['spike_max']:.2f}")
    C.write_json(C.HERE/a.json, dict(baseline_mean=bmean, baseline_seed_sd=bsd,
                                     baseline_per_seed={f'{s}|{sd}': base[(s, sd)] for s in SHORTS for sd in range(3)},
                                     variants=table))


if __name__ == '__main__':
    main()
