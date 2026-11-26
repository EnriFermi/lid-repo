"""Table of all runs: holdout / test loss on the fixed K = 64 draws and paired differences to two references:
  (a) the mean of the 5 pilot checkpoints as the protocol selected them (the official baseline),
  (b) the canonical-recipe replica trained with train.py (replica_canon_s0; EMA weights).
Paired difference = mean over the 1000 points of [mean over the 64 draws of (l_run - l_ref)]; +- = standard error
over points (resampling the 1000 points; the draws are common to both).

  .venv/bin/python -B paper/notes/spiral_autoresearch_20261120/summarize.py [prefix ...]
"""
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE/'results'


def load(path):
    with np.load(path) as z:
        return z['ls'].astype(np.float64)


def paired(a, b):
    d = (a - b).mean(0)
    return d.mean(), d.std(ddof=1)/np.sqrt(len(d))


def main():
    prefixes = sys.argv[1:]
    refs = {}
    for split in ('holdout', 'test'):
        refs[('pilot_sel', split)] = np.mean([load(RES/f'losses_pilot_s{s}_selected_{split}.npz') for s in range(5)], 0)
        refs[('pilot_fin', split)] = np.mean([load(RES/f'losses_pilot_s{s}_final_{split}.npz') for s in range(5)], 0)
        rp = HERE/'runs'/'replica_canon_s0'/f'losses_{split}.npz'
        if rp.exists():
            refs[('replica', split)] = load(rp)
    print(f"{'run':38s} {'params':>8s} {'batch':>6s} {'steps':>8s} {'rate':>7s} {'imp_s':>6s} "
          f"{'holdout':>8s} {'d_pilotsel':>16s} {'d_pilotfin':>16s} {'d_replica':>16s} {'test':>8s} {'d_test_rep':>16s} {'raw_h':>8s}")
    rows = []
    for d in sorted((HERE/'runs').iterdir()):
        r = d/'result.json'
        if not r.exists() or (prefixes and not any(d.name.startswith(p) for p in prefixes)):
            continue
        res = json.load(open(r))
        lh, lt = load(d/'losses_holdout.npz'), load(d/'losses_test.npz')
        ps, pss = paired(lh, refs[('pilot_sel', 'holdout')])
        pf, pfs = paired(lh, refs[('pilot_fin', 'holdout')])
        rr, rrs = paired(lh, refs[('replica', 'holdout')]) if ('replica', 'holdout') in refs else (np.nan, np.nan)
        tr, trs = paired(lt, refs[('replica', 'test')]) if ('replica', 'test') in refs else (np.nan, np.nan)
        print(f"{d.name:38s} {res['params']:8d} {res['batch']:6d} {res['steps']:8d} {res.get('alone_rate', np.nan):7.1f} "
              f"{res.get('implied_alone_seconds', np.nan):6.0f} {res['holdout_loss']:8.5f} {ps:+8.5f}±{pss:.5f} "
              f"{pf:+8.5f}±{pfs:.5f} {rr:+8.5f}±{rrs:.5f} {res['test_loss']:8.5f} {tr:+8.5f}±{trs:.5f} "
              f"{res.get('holdout_loss_raw_final', np.nan):8.5f}")
        rows.append(dict(name=d.name, params=res['params'], batch=res['batch'], steps=res['steps'],
                         alone_rate=res.get('alone_rate'), implied_alone_seconds=res.get('implied_alone_seconds'),
                         holdout=res['holdout_loss'], test=res['test_loss'], d_pilot_selected=ps, d_pilot_final=pf,
                         d_replica=rr, d_replica_se=rrs, d_test_replica=tr, d_test_replica_se=trs,
                         holdout_raw_final=res.get('holdout_loss_raw_final'), args=res['args']))
    json.dump(rows, open(RES/'summary.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
