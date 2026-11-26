"""Label-free scale rule: first interior local minimum of the clean-query correction C(lam)=||b(x)-x||^2/lam^2.
Reads saved first-projector benchmark curves (200 queries x 29 scales); no model evaluation."""
import csv, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
B = Path(sys.argv[1])
VARIANTS = ['vp_diffusion', 'rectified_flow', 've_diffusion', 'direct_vp_trigonometric_flow']
ORDER = ['e1_spiral_pca', 'e2_uniform_pca', 'e6_exp_pca', 'e7_crescent_moon_radius3.0',
         'e8_gaussian4_pca', 'e8_sphere4_pca', 'e8_spaghetti_pca']
def strict(maes):
    s = defaultdict(list)
    for ds, (m, d) in maes.items(): s[ds.split('_')[0]].append(np.log1p(m / abs(d)))
    return float(np.expm1(np.mean([np.mean(v) for v in s.values()])))
def first_min(c):
    """index of first interior local min; fallback: argmin before the curve's maximum."""
    for k in range(1, len(c) - 1):
        if c[k] < c[k - 1] and c[k] < c[k + 1]: return k, True
    top = int(np.argmax(c)); return int(np.argmin(c[:max(top, 1)])), False
comp = {}
for r in csv.DictReader(open(B / 'summary/strict_scores.csv')):
    comp[(r['variant'], r['representation'])] = (float(r['supervised_full_subset']), float(r['kneedle_full_subset']))
out = []
for v in VARIANTS:
    for rep in ('coefficients', 'dataset'):
        acc = defaultdict(dict); info = []
        for ds in ORDER:
            z = np.load(next((B / 'results' / v).glob(f'*__{ds}__{rep}.npz')))
            s = json.loads(next((B / 'results' / v).glob(f'*__{ds}__{rep}.json')).read_text())
            C, R, d = z['clean_bias2_curve'], z['clean_trA_curve'], float(s['true_d'])
            F = R + C; n = len(C); rows = np.arange(n); sup = s['verify']['selected_index']
            # per-query rule
            sel = [first_min(np.log(C[i] + 1e-30)) for i in range(n)]
            k = np.array([a for a, _ in sel]); found = np.mean([b for _, b in sel])
            acc['pq_resp'][ds] = (np.abs(R[rows, k] - d).mean(), d); acc['pq_full'][ds] = (np.abs(F[rows, k] - d).mean(), d)
            # per-condition rule: pooled median log C curve
            kc, fc = first_min(np.median(np.log(C + 1e-30), 0))
            acc['pc_resp'][ds] = (np.abs(R[:, kc] - d).mean(), d); acc['pc_full'][ds] = (np.abs(F[:, kc] - d).mean(), d)
            # oracle best fixed scale (uses labels) and supervised index on this subset
            acc['oracle_full'][ds] = (np.abs(F - d).mean(0).min(), d); acc['oracle_resp'][ds] = (np.abs(R - d).mean(0).min(), d)
            acc['sup_resp'][ds] = (np.abs(R[:, sup] - d).mean(), d)
            info.append(dict(ds=ds, d=d, sup_k=sup, pc_k=kc, pc_found=fc, pq_k_median=float(np.median(k)), pq_found=float(found),
                             mae_full_pc=acc['pc_full'][ds][0], mae_full_sup=float(np.abs(F[:, sup] - d).mean()),
                             mae_resp_pc=acc['pc_resp'][ds][0], mae_resp_sup=acc['sup_resp'][ds][0]))
        row = dict(variant=v, rep=rep, **{k2: strict(a) for k2, a in acc.items()},
                   sup_full=comp[(v, rep)][0], kneedle_full=comp[(v, rep)][1], cells=info)
        out.append(row)
        print(f"{v:30s} {rep:12s} | minC per-cond: full {row['pc_full']:7.3f} resp {row['pc_resp']:7.3f} | per-query: full {row['pq_full']:7.3f} resp {row['pq_resp']:7.3f} | supervised full {row['sup_full']:6.3f} resp {row['sup_resp']:6.3f} | kneedle full {row['kneedle_full']:7.3f} | oracle full {row['oracle_full']:6.3f} resp {row['oracle_resp']:6.3f}")
json.dump(out, open(Path(sys.argv[2]), 'w'), indent=1)
