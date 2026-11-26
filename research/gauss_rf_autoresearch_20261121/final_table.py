"""Markdown tables for the README: per task and aggregated, selection set (and test if test256.npz exist).

  python -B final_table.py pack[+pack2]/variant[,...] [--split sel|test]   (pack1+pack2 merges seeds)
Per variant and task: e_T, e_F (mean over its seeds of the mean |model - exact| over 256 points x 29 lambdas), the
lambda <= 1 / > 1 parts, seed sd of the curves (mean over points and lambdas of the across-seed sd), paired
difference to the grid model with the same seed (mean over seeds +- sd over seeds), held-out losses and their paired
difference (mean over seeds of the per-point mean difference; +- = SE over the 1000 points, averaged over seeds).
"""
import argparse
import json
from collections import defaultdict

import numpy as np

import common as C
import summarize as SM

SHORTS = [s for _, _, s in C.TASKS]


def load(pv, split):
    packs, var = pv.split('/')
    out = defaultdict(dict)
    for rj in sorted(f for pack in packs.split('+') for f in (C.HERE/'runs'/pack).glob('*/result.json')):
        r = json.loads(rj.read_text())
        if r['variant'] != var:
            continue
        sel = np.load(rj.parent/'selection.npz')
        if split == 'test':
            f = rj.parent/'test256.npz'
            if not f.is_file():
                continue
            z = np.load(f)
            T, F = z['T'], z['F']
        else:
            T, F = sel['T'], sel['F']
        out[r['task']][r['seed']] = dict(T=T, F=F, lv=sel['lv'], ls=sel['ls'], r=r)
    return out


def main():
    p = argparse.ArgumentParser(); p.add_argument('variants'); p.add_argument('--split', default='sel')
    a = p.parse_args()
    refs = SM.references(a.split)
    bfile = 'results/baseline_curves.npz' if a.split == 'sel' else 'results/baseline_test256.npz'
    bz = np.load(C.HERE/bfile); bl = np.load(C.HERE/'results/baseline_curves.npz')
    res = {}
    for pv in ['BASELINE']+a.variants.split(','):
        rows = {}
        for s in SHORTS:
            if pv == 'BASELINE':
                seeds = {sd: dict(T=bz[f'{s}__s{sd}__T'], F=bz[f'{s}__s{sd}__F'], lv=bl[f'{s}__s{sd}__lv'],
                                  ls=bl[f'{s}__s{sd}__ls']) for sd in range(3)}
            else:
                seeds = load(pv, a.split).get(s, {})
            if not seeds:
                continue
            sc = {sd: SM.task_score(v['T'], v['F'], refs[s]) for sd, v in seeds.items()}
            row = {k: float(np.mean([x[k] for x in sc.values()])) for k in next(iter(sc.values()))}
            row['n'] = len(sc)
            row['sdT'] = SM.seed_sd([v['T'] for v in seeds.values()])
            row['sdF'] = SM.seed_sd([v['F'] for v in seeds.values()])
            row['lv'] = float(np.mean([v['lv'].mean() for v in seeds.values()]))
            row['ls'] = float(np.mean([v['ls'].mean() for v in seeds.values()]))
            dT, dF, dlv, dls, selv, sels = [], [], [], [], [], []
            for sd, v in seeds.items():
                if sd > 2:
                    continue
                b = SM.task_score(bz[f'{s}__s{sd}__T'], bz[f'{s}__s{sd}__F'], refs[s])
                dT.append(sc[sd]['T']-b['T']); dF.append(sc[sd]['F']-b['F'])
                d1 = v['lv']-bl[f'{s}__s{sd}__lv']; d2 = v['ls']-bl[f'{s}__s{sd}__ls']
                dlv.append(d1.mean()); dls.append(d2.mean())
                selv.append(d1.std()/np.sqrt(len(d1))); sels.append(d2.std()/np.sqrt(len(d2)))
            row.update(dT=float(np.mean(dT)), dT_sd=float(np.std(dT, ddof=1)) if len(dT) > 1 else None,
                       dF=float(np.mean(dF)), dF_sd=float(np.std(dF, ddof=1)) if len(dF) > 1 else None,
                       dlv=float(np.mean(dlv)), dlv_se=float(np.mean(selv)), dls=float(np.mean(dls)), dls_se=float(np.mean(sels)))
            rows[s] = row
        res[pv] = rows
    base = res['BASELINE']
    print(f'split = {a.split}')
    print('| variant | task | seeds | e_T | e_F | e_T λ≤1 / λ>1 | e_F λ≤1 / λ>1 | seed sd T / F | paired Δe_T (± seed sd) | paired Δe_F | held-out velocity | Δ (± SE) | held-out score | Δ (± SE) |')
    print('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    agg = {}
    for pv, rows in res.items():
        for s in SHORTS:
            if s not in rows:
                continue
            r = rows[s]
            f = lambda x: '—' if x is None else f'{x:.3f}'
            print(f"| {pv} | {s} | {r['n']} | {r['T']:.3f} | {r['F']:.3f} | {r['T_lo']:.3f} / {r['T_hi']:.3f} | "
                  f"{r['F_lo']:.3f} / {r['F_hi']:.3f} | {f(r['sdT'])} / {f(r['sdF'])} | "
                  + ('—' if pv == 'BASELINE' else f"{r['dT']:+.3f} ± {f(r['dT_sd'])}") + ' | '
                  + ('—' if pv == 'BASELINE' else f"{r['dF']:+.3f} ± {f(r['dF_sd'])}")
                  + f" | {r['lv']:.4f} | " + ('—' if pv == 'BASELINE' else f"{r['dlv']:+.4f} ± {r['dlv_se']:.4f}")
                  + f" | {r['ls']:.4f} | " + ('—' if pv == 'BASELINE' else f"{r['dls']:+.4f} ± {r['dls_se']:.4f}") + ' |')
        if len(rows) == 7:
            g = lambda k: float(np.exp(np.mean([np.log(rows[s][k]/base[s][k]) for s in SHORTS])))
            agg[pv] = dict(T=g('T'), F=g('F'), TF=float(np.sqrt(g('T')*g('F'))),
                           lo=float(np.exp(np.mean([np.log(rows[s][k+'_lo']/base[s][k+'_lo']) for s in SHORTS for k in 'TF']))),
                           hi=float(np.exp(np.mean([np.log(rows[s][k+'_hi']/base[s][k+'_hi']) for s in SHORTS for k in 'TF']))),
                           sdT=float(np.exp(np.mean([np.log(rows[s]['sdT']/base[s]['sdT']) for s in SHORTS]))) if all(rows[s]['sdT'] for s in SHORTS) else None,
                           sdF=float(np.exp(np.mean([np.log(rows[s]['sdF']/base[s]['sdF']) for s in SHORTS]))) if all(rows[s]['sdF'] for s in SHORTS) else None)
    print()
    print('| variant | summary T | summary F | summary T and F | λ ≤ 1 | λ > 1 | seed sd T / F (rel. to base) |')
    print('|---|---|---|---|---|---|---|')
    for pv, g in agg.items():
        f = lambda x: '—' if x is None else f'{x:.3f}'
        print(f"| {pv} | {g['T']:.3f} | {g['F']:.3f} | {g['TF']:.3f} | {g['lo']:.3f} | {g['hi']:.3f} | {f(g['sdT'])} / {f(g['sdF'])} |")
    C.write_json(C.HERE/f'results/final_table_{a.split}.json', dict(per_task=res, aggregate=agg))


if __name__ == '__main__':
    main()
