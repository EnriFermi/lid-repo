"""Per-model step budget on Arrow as a function of the number of H100s (12 h wall clock for the whole grid).

Model of the wall time (same as the wall-time model of the gent_grid_winner grid, whose overhead numbers were measured on its two H100s):
  per GPU: T = S * B * C / (N * R)  +  n * c_post  +  P * o  +  tail,   required 1.1 * T <= 12 h
  C = trained cores of the whole grid (2 per two-head model, 1 per ball), N = number of GPUs, R = packed rate of one
  GPU in core-samples/s at the chosen batch B and pack size K, n = cells per GPU, c_post = 10.3 s of training lost per
  cell while its phase 2 (curves, 6 CPU workers) runs behind, P = packs per GPU (pack = K two-head models),
  o = per-pack overhead (setup, compile, capture, checkpoints/trace, final writes): 200 s at K = 32 (measured by the
  grid), taken as 100 s + 3.5 s per model (300 s at K = 56) with --ckpt-every ~ S/4; tail = phase 2 of the last pack
  = min(n, K)/6 workers x 108 s per cell (grid measurement).
Grids: 441 models = 420 two-head + 21 balls (861 cores); 525 models = + the nu = 2.5 column (84 two-head models,
1029 cores).
  python -B arrow_budget.py   -> results/arrow_budget.json
"""
import json
import math

import common as C

HOURS, MARGIN, C_POST, T_CELL, WORKERS = 12.0, 1.1, 10.3, 108.0, 6
GRIDS = {441: dict(models=441, cores=861), 525: dict(models=525, cores=1029)}


def steps(N, grid, B, R, K):
    g = GRIDS[grid]
    n = g['models']/N
    P = math.ceil(n/K)
    o = 100.0+3.5*K
    tail = min(n, K)/WORKERS*T_CELL
    train = HOURS*3600/MARGIN-n*C_POST-P*o-tail
    return int(train*N*R/(g['cores']*B)), dict(train_s_per_gpu=train, packs_per_gpu=P, cells_per_gpu=n,
                                               post_s=n*C_POST, overhead_s=P*o, tail_s=tail)


def main():
    rates = json.loads((C.HERE/'results/rates.json').read_text())
    out = []
    for name, r in rates.items():
        for N in (2, 4, 8):
            for grid in (441, 525):
                S, info = steps(N, grid, r['batch'], r['rate'], r['K'])
                out.append(dict(recipe=name, N_gpu=N, grid=grid, batch=r['batch'], K=r['K'], rate=r['rate'], steps=S,
                                samples_per_model=S*r['batch'], **info))
                print(f"{name:28s} N={N} grid={grid}: S = {S:7d} at B={r['batch']} (K={r['K']}, R={r['rate']:.3g})")
    C.write_json(C.HERE/'results/arrow_budget.json', out)
    base = 2*70000*4096/rates['grid recipe (B 4096)']['rate']
    print()
    print('| N_GPU | models | grid recipe: S at B 4096 | recipe v2a: S at B 1024 | per-model budget / grid budget | GPU training, h | phase 2 + overhead + tail, h |')
    print('|---|---|---|---|---|---|---|')
    for N in (2, 4, 8):
        for grid in (441, 525):
            a = next(o for o in out if o['N_gpu'] == N and o['grid'] == grid and o['batch'] == 4096)
            b = next(o for o in out if o['N_gpu'] == N and o['grid'] == grid and o['batch'] == 1024)
            rel = 2*a['steps']*4096/a['rate']/base
            print(f"| {N} | {grid} | {a['steps']:,} | {b['steps']:,} | {rel:.2f}× | {b['train_s_per_gpu']/3600:.2f} | "
                  f"{(b['post_s']+b['overhead_s']+b['tail_s'])/3600:.2f} |".replace(',', ' '))


if __name__ == '__main__':
    main()
