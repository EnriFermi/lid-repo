"""Held-out loss guard: velocity and score loss on the 1000 protocol holdout points, 64 common draws per point.

Per task: L = mean over the 1000 points x 64 draws (copy of gent_grid_winner/heldout_loss.losses, generators seeded
20261121 / 20261122, FP32). Grid: the 3 b2_ninf models; new: the members of PACK/VARIANT.
Columns: mean over seeds, sd over seeds; relative change of the means; z = (new mean - grid mean) / sqrt(sd_g^2/n_g +
sd_n^2/n_n) (seed noise; with one new seed sd_n is taken equal to sd_g); paired per-point SE of the same-seed
difference (draw + point noise only, much smaller than the seed noise).
  python -B guard.py pack/variant [...]   -> results/guard_<pack>_<variant>.json
"""
import json
import sys

import numpy as np

import common as C
from final_table import load, SHORTS


def main():
    bl = np.load(C.HERE/'results/baseline_curves.npz')
    for pv in sys.argv[1:]:
        seeds_by_task = load(pv, 'sel')
        rows = []
        print(f'\n{pv}')
        print('| task | seeds | velocity: grid (sd) | velocity: new (sd) | Δ % | z | score: grid (sd) | score: new (sd) | Δ % | z |')
        print('|---|---|---|---|---|---|---|---|---|---|')
        for s in SHORTS:
            seeds = seeds_by_task.get(s, {})
            if not seeds:
                continue
            row = dict(task=s, n=len(seeds))
            cells = []
            for key in ('lv', 'ls'):
                g = np.array([bl[f'{s}__s{sd}__{key}'].mean() for sd in range(3)])
                n = np.array([v[key].mean() for v in seeds.values()])
                sdg = g.std(ddof=1); sdn = n.std(ddof=1) if len(n) > 1 else sdg
                z = (n.mean()-g.mean())/np.sqrt(sdg**2/3+sdn**2/len(n))
                pse = float(np.mean([(v[key]-bl[f'{s}__s{sd}__{key}']).std()/np.sqrt(len(v[key]))
                                     for sd, v in seeds.items() if sd <= 2]))
                row[key] = dict(grid=float(g.mean()), grid_sd=float(sdg), new=float(n.mean()),
                                new_sd=float(n.std(ddof=1)) if len(n) > 1 else None,
                                rel=float(n.mean()/g.mean()-1), z=float(z), paired_point_se=pse)
                f = lambda x: '—' if x is None else f'{x:.4f}'
                cells.append(f"{g.mean():.4f} ({sdg:.4f}) | {n.mean():.4f} ({f(row[key]['new_sd'])}) | "
                             f"{100*row[key]['rel']:+.2f} | {z:+.1f}")
            rows.append(row)
            print(f"| {s} | {len(seeds)} | " + ' | '.join(cells) + ' |')
        if len(rows) == 7:
            for key in ('lv', 'ls'):
                gm = float(np.exp(np.mean([np.log(r[key]['new']/r[key]['grid']) for r in rows])))
                print(f'{key}: geometric mean ratio new/grid over 7 tasks = {gm:.4f}')
        C.write_json(C.HERE/f"results/guard_{pv.replace('/', '_')}.json", rows)


if __name__ == '__main__':
    main()
