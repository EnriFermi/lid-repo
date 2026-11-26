"""Leave-one-model-out shift: k = argvalley(C) + offset, offset = median(sup_k - valley_k) over the other 3 models."""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
B = Path(sys.argv[1]); res = json.load(open('mincorr.json'))
def strict(maes):
    s = defaultdict(list)
    for ds, (m, d) in maes.items(): s[ds.split('_')[0]].append(np.log1p(m / abs(d)))
    return float(np.expm1(np.mean([np.mean(v) for v in s.values()])))
for rep in ('coefficients', 'dataset'):
    rows = [r for r in res if r['rep'] == rep]
    for r in rows:
        others = [c['sup_k'] - c['pc_k'] for o in rows if o is not r for c in o['cells']]
        off = int(round(np.median(others))); mf, mr = {}, {}
        for c in r['cells']:
            z = np.load(next((B / 'results' / r['variant']).glob(f"*__{c['ds']}__{rep}.npz")))
            C, R = z['clean_bias2_curve'], z['clean_trA_curve']; F = R + C
            k = int(np.clip(c['pc_k'] + off, 0, C.shape[1] - 1)); d = c['d']
            mf[c['ds']] = (np.abs(F[:, k] - d).mean(), d); mr[c['ds']] = (np.abs(R[:, k] - d).mean(), d)
        g = z['grid']; step = float(np.exp(np.mean(np.diff(np.log(g)))))
        print(f"{r['variant']:30s} {rep:12s} offset={off:+d} (x{step**off:6.1f} in lambda) | valley+offset: full {strict(mf):6.3f} resp {strict(mr):6.3f} | valley: full {r['pc_full']:6.3f} | supervised full {r['sup_full']:6.3f} | const d=1: 0.485")
