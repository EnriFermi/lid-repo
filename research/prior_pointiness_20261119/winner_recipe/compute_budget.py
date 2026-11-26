"""Step budget per model for the 441-model grid (21 noise distributions x 7 tasks x 3 seeds) in 12 h on 2 H100.

Budget: T = 2 GPUs x 12 h = 86 400 GPU-seconds, no other jobs.
Per-model GPU time = 1.15 x (1.25 x S x B / R + 2 x t_eval), where
  R      = aggregate training samples/s of one GPU at the best measured packing for batch B (throughput.jsonl),
  1.25   = assumed training overhead of the second (kernel-score) head,
  t_eval = measured Full-LID evaluation time of one model (1000 test + 1000 holdout points, 29 lambdas,
           protocol readout; lid_curves/timing.jsonl), doubled for the second head,
  1.15   = margin for overheads.
441 x per-model time <= T  =>  S = (T / (441 x 1.15) - 2 t_eval) x R / (1.25 B).
Also printed: the pack-granular schedule (ceil(441/K) packs split over 2 GPUs, a partial pack costs a full one).
"""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
T, N, HEAD_TRAIN, HEAD_EVAL, MARGIN, GPUS = 2*12*3600, 441, 1.25, 2.0, 1.15, 2


def main():
    recs = {}
    for line in (HERE/'throughput.jsonl').read_text().splitlines():
        r = json.loads(line)
        if r.get('label') == 'sweep' and r['compile']:
            recs[(r['K'], r['batch'])] = r
    times = [json.loads(line) for line in (HERE/'lid_curves'/'timing.jsonl').read_text().splitlines()]
    tot = sorted(t['total_seconds'] for t in times)
    t_eval = tot[len(tot)//2]
    print(f'LID evaluation per model (test + holdout Full curves): median of {len(tot)} = {t_eval:.1f} s; all: '
          + ', '.join(f'{v:.1f}' for v in tot) + ' s (the slow ones ran while the host CPU was heavily loaded)')
    per_model = T/(N*MARGIN)
    print(f'GPU-seconds per model available: T / (441 x 1.15) = {T} / {N*MARGIN:.2f} = {per_model:.1f} s; '
          f'minus evaluation 2 x {t_eval:.1f} s -> training {per_model - HEAD_EVAL*t_eval:.1f} s (incl. the 1.25 head factor)')
    out = {}
    for B in sorted({b for _, b in recs}):
        best = max((r for (k, b), r in recs.items() if b == B), key=lambda r: r['samples_per_s'])
        R = best['samples_per_s']
        S = (per_model - HEAD_EVAL*t_eval)*R/(HEAD_TRAIN*B)
        K, sps = best['K'], best['steps_per_s']
        packs = math.ceil(N/K); per_gpu_packs = math.ceil(packs/GPUS); per_gpu_models = math.ceil(N/GPUS)
        # pack-granular: per GPU  1.15 x (packs x 1.25 S / sps + models x 2 t_eval) <= 12 h
        S_pack = (T/GPUS/MARGIN - per_gpu_models*HEAD_EVAL*t_eval)*sps/(HEAD_TRAIN*per_gpu_packs)
        out[B] = dict(K=K, R=R, steps_per_s=sps, S=S, S_pack=S_pack)
        print(f'batch {B:5d}: best K = {K:2d}, R = {R/1e6:.2f} M samples/s ({sps:.1f} steps/s per model) -> '
              f'S = {S:,.0f} steps = {S*B/1e6:,.0f} M samples per model; pack-granular ({packs} packs, '
              f'{per_gpu_packs} per GPU): S = {S_pack:,.0f}')
    # sensitivity: sustained (~150 s) rates, slow evaluation (loaded host), 20% slower training
    sus = {}
    for line in (HERE/'throughput.jsonl').read_text().splitlines():
        r = json.loads(line)
        if r.get('label') == 'sustained':
            sus[(r['K'], r['batch'])] = r['samples_per_s']
    print('sensitivity (formula S, no pack granularity):')
    for B, o in out.items():
        R_s = sus.get((o['K'], B))
        for lab, R, te in (('short-run R, median eval', o['R'], t_eval),
                           ('sustained 150 s R, median eval', R_s, t_eval),
                           ('short-run R, slowest eval', o['R'], tot[-1]),
                           ('short-run R x 0.8, median eval', 0.8*o['R'], t_eval)):
            if R:
                Sx = (per_model - HEAD_EVAL*te)*R/(HEAD_TRAIN*B)
                print(f'  batch {B:5d} K {o["K"]:2d} | {lab:32s}: R {R/1e6:.2f} M/s, t_eval {te:.1f} s -> S = {Sx:,.0f}')
    json.dump(dict(t_eval=t_eval, t_eval_all=tot, per_model_seconds=per_model, by_batch=out, sustained=
                   {f'{k}x{b}': v for (k, b), v in sus.items()}), open(HERE/'budget.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
