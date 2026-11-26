"""Markdown table of the secondary metric (protocol test MAE, lambda selected on the holdout) for the README.

  python -B protocol_table.py PACK[,PACK...]   (reads results/protocol_baseline.json and results/protocol_<PACK>.json)
Baseline: mean (min-max) over the 3 grid seeds; packs: their seed-0 model (or the mean over the seeds present).
"""
import json
import sys

import numpy as np

import common as C

SHORTS = [s for _, _, s in C.TASKS]


def main():
    packs = sys.argv[1].split(',')
    base = json.loads((C.HERE/'results/protocol_baseline.json').read_text())
    data = {p: json.loads((C.HERE/f'results/protocol_{p}.json').read_text()) for p in packs
            if (C.HERE/f'results/protocol_{p}.json').is_file()}
    cols = [('all', 'full_mae', 'Full, all λ'), ('all', 'response_mae', 'Response, all λ'),
            ('lam1', 'full_mae', 'Full, λ ≤ 1'), ('lam1', 'response_mae', 'Response, λ ≤ 1')]
    for sel, key, title in cols:
        print(f'\n{title}:\n')
        print('| task | grid (3 seeds: mean [min–max]) | ' + ' | '.join(f'{p} (seed 0)' for p in data) + ' |')
        print('|---|---|' + '---|'*len(data))
        for s in SHORTS:
            b = [r[sel][key] for r in base if r['task'] == s]
            cells = []
            for p, rows in data.items():
                v = [r[sel][key] for r in rows if r['task'] == s]
                lam = [r[sel]['lam'] for r in rows if r['task'] == s]
                cells.append(f'{np.mean(v):.3f} (λ {lam[0]:.3g})' if v else '—')
            print(f'| {s} | {np.mean(b):.3f} [{min(b):.3f}–{max(b):.3f}] | ' + ' | '.join(cells) + ' |')


if __name__ == '__main__':
    main()
