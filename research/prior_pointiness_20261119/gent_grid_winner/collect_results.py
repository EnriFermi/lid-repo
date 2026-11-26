"""Collect test metrics of every complete cell of the winner beta x nu grid into results_table.json.

One row per complete cell (runs/<b..>_<n..>/seed<s>/<task>/complete.json): beta, nu, seed, task, Full and Response test
MAE at the lambda selected on the held-out source-train split (1000 points), the selected lambda index, and whether the
cell was retrained in the 2026-11-21 rerun (safe Gamma sampler; sources with nu/beta < 1). The ball (one core, no
score head) has Response only: full_mae = None.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
rerun = {j['rel'] for pk in json.loads((HERE/'plan_rerun.json').read_text())['packs'] for j in pk['jobs']}
rows = []
for c in sorted((HERE/'runs').glob('*/seed*/*/complete.json')):
    rel = str(c.parent.relative_to(HERE/'runs'))
    src, seed, task = rel.split('/')
    b, n = src[1:].split('_n')
    r = json.loads(c.read_text())
    m = r['metrics']
    rows.append(dict(rel=rel, beta=b, nu=n, seed=int(seed[4:]), task=task.split('__')[1],
                     full_mae=m['full']['mae'] if 'full' in m else None, response_mae=m['response']['mae'],
                     selected_index=r['selection']['selected_index'], selected_lambda=r['selected_lambda'],
                     rerun_20261121=rel in rerun, machine=r['resolved']['pack']['machine']))
(HERE/'results_table.json').write_text(json.dumps(rows, indent=1))
print(len(rows), 'complete cells;', sum(r['rerun_20261121'] for r in rows), 'from the rerun')
