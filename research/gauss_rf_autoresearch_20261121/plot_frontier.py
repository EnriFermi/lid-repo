"""Quality vs cost: aggregate curve score (selection set) against GPU-seconds per model at Arrow-like packing.

Cost of a model = 2 cores x S x B / R, R = packed rate of one H100 in core-samples/s for that batch
(results/rates.json: B 4096 at K = 32, B 1024 at K = 56); relative to the grid model (S = 70 000, B 4096).
Aggregate = geometric mean over 7 tasks x {T, F} of e / e_baseline (baseline = mean of the 3 grid seeds); 1 = grid.
Filled markers: 3 seeds (mean of the per-seed aggregates); open: 1 seed (seed 0).
  python -B plot_frontier.py   -> plots/frontier.png, results/frontier.json
"""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import common as C

FAMILIES = {   # label: (arch skip, batch, t sampler)
    'grid recipe (B 4096)': (0, 4096, 'u'),
    'B 1024 (recipe v2a)': (0, 1024, 'u'),
    'skip, B 4096 (uniform task stuck)': (1, 4096, 'u'),
    'skip + B 1024 (uniform task stuck)': (1, 1024, 'u'),
    'skip + B 1024, mix t 0.8 (non-uniform; spaghetti fails)': (1, 1024, 'mix:0.8'),
    'skip + B 1024, mix t 0.5 (non-uniform; spaghetti fails)': (1, 1024, 'mix:0.5'),
    'B 1024, mix t 0.5 (non-uniform)': (0, 1024, 'mix:0.5'),
}


def main():
    rates = json.loads((C.HERE/'results/rates.json').read_text())
    rate = {r['batch']: r['rate'] for r in rates.values()}
    base_cost = 2*70000*4096/rate[4096]
    summ = json.loads((C.HERE/'results/summary.json').read_text())['variants']
    pts = []
    for v in summ:
        rec = v['recipe']
        skip = int(rec['arch'].get('skip', 0))
        ts = rec['member'].get('tsamp', 'u')
        fam = next((k for k, f in FAMILIES.items() if f == (skip, v['batch'], ts)), None)
        if fam is None or v['n_seeds'] < 1 or v['batch'] not in rate:
            continue
        cost = 2*v['steps']*v['batch']/rate[v['batch']]
        pts.append(dict(family=fam, pack=v['pack'], variant=v['variant'], steps=v['steps'], batch=v['batch'],
                        n_seeds=v['n_seeds'], cost_s=cost, cost_rel=cost/base_cost, agg=v['agg'], agg_lo=v['agg_lo'],
                        agg_hi=v['agg_hi'], dlv_rel=v['dlv_rel'], dls_rel=v['dls_rel']))
    # v2a seeds 1, 2 were trained in a second pack: use the merged 3-seed aggregate of final_table.py if present
    merged = 'f1_b1024_u_1x+f2_b1024_u_1x_s12/b1024_u_1x'
    ft = C.HERE/'results/final_table_sel.json'
    agg = json.loads(ft.read_text())['aggregate'] if ft.is_file() else {}
    pts = [p for p in pts if p['pack'] != 'f2_b1024_u_1x_s12']
    if merged in agg:
        n = min(r['n'] for r in json.loads(ft.read_text())['per_task'][merged].values())
        for p in pts:
            if p['pack'] == 'f1_b1024_u_1x':
                p.update(agg=agg[merged]['TF'], agg_lo=agg[merged]['lo'], agg_hi=agg[merged]['hi'], n_seeds=n)
    pts.append(dict(family='grid recipe (B 4096)', pack='grid', variant='b2_ninf', steps=70000, batch=4096, n_seeds=3,
                    cost_s=base_cost, cost_rel=1.0, agg=1.0, agg_lo=1.0, agg_hi=1.0, dlv_rel=0.0, dls_rel=0.0))
    fams = list(FAMILIES)
    cols = plt.cm.viridis(np.linspace(0, 0.9, len(fams)))
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    for ax, key, title in zip(axes, ('agg', 'agg_lo', 'agg_hi'), ('all 29 λ', 'λ ≤ 1', 'λ > 1')):
        for fam, col in zip(fams, cols):
            q = sorted([p for p in pts if p['family'] == fam], key=lambda p: p['cost_rel'])
            if not q:
                continue
            ax.plot([p['cost_rel'] for p in q], [p[key] for p in q], '-', color=col, lw=1.2, alpha=.7)
            mk = 's' if 'non-uniform' in fam else 'o'
            for p in q:
                ax.plot(p['cost_rel'], p[key], mk, ms=8, color=col, mfc=col if p['n_seeds'] >= 3 else 'white', mew=2)
            ax.plot([], [], mk+'-', color=col, label=fam)
        ax.axhline(1, color='gray', lw=.8, ls=':')
        ax.axvline(1, color='gray', lw=.8, ls=':')
        ax.set_xscale('log'); ax.set_yscale('log')
        ax.set_xlabel('GPU cost per model / cost of the grid model (packed)')
        ax.set_ylabel('curve error / grid error (geom. mean, 7 tasks × {T, F})')
        ax.set_title(f'selection set, {title}')
        ax.grid(alpha=.3, which='both')
    axes[0].legend(fontsize=7.5, loc='upper right')
    fig.text(0.5, 0.005, 'filled: 3 seeds; open: seed 0 only. Lower is better. Non-uniform t is marked in the legend.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out = C.HERE/'plots/frontier.png'
    fig.savefig(out, dpi=130)
    C.write_json(C.HERE/'results/frontier.json', pts)
    print(out)


if __name__ == '__main__':
    main()
