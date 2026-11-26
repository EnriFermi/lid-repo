"""Markdown table for the README: groups of runs (seeds) -> mean +- sd over seeds of the holdout and test loss
(fixed K = 64 draws per point), and paired differences of the group's seed-mean loss array to
(a) the 5 pilot checkpoints as selected by the protocol (official baseline, mean over 5 seeds),
(b) the 5 pilot checkpoints' final weights, (c) the canonical-recipe replica trained with train.py.
+- after a paired difference = standard error over the 1000 points.

  .venv/bin/python -B paper/notes/spiral_autoresearch_20261120/final_table.py
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; RES = HERE/'results'


def L(p):
    return np.load(p)['ls'].astype(np.float64)


def paired(a, b):
    d = (a - b).mean(0)
    return d.mean(), d.std(ddof=1)/np.sqrt(len(d))


def run_group(prefixes):
    out = []
    for pre in prefixes:
        d = HERE/'runs'/pre
        if (d/'result.json').exists():
            out.append(d)
    return out


GROUPS = [
    ('replica: canonical recipe in train.py (b256, 128k steps, LR 2e-4 + cosine 8k, EMA 0.999 from 120k), FP32', ['replica_canon_s0']),
    ('B/8: same recipe, b256, more steps (212k), TF32', ['p1_b256_lr2e-4_canonsched']),
    ('B/8: b1024, LR 5e-4, cosine, TF32', ['p1_b1024_lr5e-4']),
    ('B/8: b4096, LR 5e-4', ['p1_b4096_lr5e-4']),
    ('B/8: b4096, LR 1e-3 (phase-2 base; seeds 0, 1)', ['p1_b4096_lr1e-3', 'p2_base_s1']),
    ('B/8: b4096, LR 2e-3', ['p1_b4096_lr2e-3']),
    ('B/8: b4096, LR 1e-3, FP32 (no TF32)', ['p1_b4096_lr1e-3_fp32']),
    ('B/8: b16384, LR 1e-3', ['p1_b16384_lr1e-3']),
    ('B/8: b16384, LR 3e-3', ['p1_b16384_lr3e-3']),
    ('B/8: base + 30% of t near one (tsample hi)', ['p2_thi']),
    ('B/8: base + width 1024', ['p2_w1024']),
    ('B/8: base + learned path diag(a(t))·x_t', ['p2_film']),
    ('B/8: base + features log((1−t)/t)', ['p2_tboth']),
    ('B/8: base + modulation ×1.0 instead of ×0.1', ['p2_mod1']),
    ('B/8: base, EMA 0.9999 from 50%', ['p2_ema9999']),
    ('B: b4096, LR 1e-3, cosine, TF32 (WINNER)', ['f_b4096_s0', 'f_b4096_s1', 'f_b4096_s2']),
    ('B: same without TF32 (FP32)', ['f_b4096_fp32_s0']),
    ('B: same, peak LR 3e-4', ['f_b4096_lr3e-4_s0', 'f_b4096_lr3e-4_s1', 'f_b4096_lr3e-4_s2']),
]


def main():
    refs = {}
    for split in ('holdout', 'test'):
        refs[('sel', split)] = np.mean([L(RES/f'losses_pilot_s{s}_selected_{split}.npz') for s in range(5)], 0)
        refs[('fin', split)] = np.mean([L(RES/f'losses_pilot_s{s}_final_{split}.npz') for s in range(5)], 0)
        refs[('rep', split)] = L(HERE/'runs'/'replica_canon_s0'/f'losses_{split}.npz')
    base = json.load(open(RES/'baseline_eval.json'))
    lines = ['| configuration | parameters | batch | steps | steps/s alone | training time alone, s | '
             'holdout, mean ± sd over seeds (n) | Δ vs pilots (selected weights) | Δ vs pilots (final weights) | '
             'Δ vs replica | test, mean ± sd | Δ test vs pilots (selected) | Δ test vs replica |',
             '|' + '---|'*13]
    for which, lab in (('selected', 'BASE: 5 pilot checkpoints as selected by the protocol (b256, 128k steps)'),
                       ('final', '5 pilot runs, final raw weights at step 128k')):
        h = [base['holdout'][f'pilot_s{s}_{which}']['mean'] for s in range(5)]
        t = [base['test'][f'pilot_s{s}_{which}']['mean'] for s in range(5)]
        arr = refs[('sel' if which == 'selected' else 'fin', 'holdout')]
        arrt = refs[('sel' if which == 'selected' else 'fin', 'test')]
        a, ase = paired(arr, refs[('sel', 'holdout')]); b, bse = paired(arr, refs[('fin', 'holdout')])
        c, cse = paired(arr, refs[('rep', 'holdout')])
        e, ese = paired(arrt, refs[('sel', 'test')]); f, fse = paired(arrt, refs[('rep', 'test')])
        lines.append(f'| {lab} | 2 698 014 | 256 | 128 000 | 93.2 (canonical measurement) | 1375 | {np.mean(h):.5f} ± {np.std(h, ddof=1):.5f} (5) | '
                     f'{a:+.5f} ± {ase:.5f} | {b:+.5f} ± {bse:.5f} | {c:+.5f} ± {cse:.5f} | {np.mean(t):.5f} ± {np.std(t, ddof=1):.5f} | '
                     f'{e:+.5f} ± {ese:.5f} | {f:+.5f} ± {fse:.5f} |')
    for lab, names in GROUPS:
        ds = run_group(names)
        if not ds:
            continue
        rs = [json.load(open(d/'result.json')) for d in ds]
        lh = np.mean([L(d/'losses_holdout.npz') for d in ds], 0)
        lt = np.mean([L(d/'losses_test.npz') for d in ds], 0)
        h = [r['holdout_loss'] for r in rs]; t = [r['test_loss'] for r in rs]
        sd = lambda v: f'{np.std(v, ddof=1):.5f}' if len(v) > 1 else '—'
        a, ase = paired(lh, refs[('sel', 'holdout')]); b, bse = paired(lh, refs[('fin', 'holdout')])
        c, cse = paired(lh, refs[('rep', 'holdout')])
        e, ese = paired(lt, refs[('sel', 'test')]); f, fse = paired(lt, refs[('rep', 'test')])
        r0 = rs[0]
        steps = '/'.join(str(r['steps']) for r in rs) if len({r['steps'] for r in rs}) > 1 else str(r0['steps'])
        rate = np.mean([r['alone_rate'] for r in rs]); imp = max(r['implied_alone_seconds'] for r in rs)
        pstr = f"{r0['params']:,}".replace(',', ' ')
        lines.append(f"| {lab} | {pstr} | {r0['batch']} | {steps} | {rate:.0f} | {imp:.0f} | "
                     f"{np.mean(h):.5f} ± {sd(h)} ({len(h)}) | {a:+.5f} ± {ase:.5f} | {b:+.5f} ± {bse:.5f} | {c:+.5f} ± {cse:.5f} | "
                     f"{np.mean(t):.5f} ± {sd(t)} | {e:+.5f} ± {ese:.5f} | {f:+.5f} ± {fse:.5f} |")
    txt = '\n'.join(lines)
    (RES/'final_table.md').write_text(txt + '\n')
    print(txt)


if __name__ == '__main__':
    main()
