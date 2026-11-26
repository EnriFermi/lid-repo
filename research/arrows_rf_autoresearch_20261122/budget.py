"""Step budget of the Arrows beta x nu grid (75 models) on N H100s; writes budget.json.

Cost of one model (measured on one H100, one model at a time):
    T(S) = S * B / R_train  +  rows / R_eval  +  o
  R_train: training samples/s of the recipe (two cores; the ball trains one core: measured rate of its smoke run),
  rows = (n_holdout + n_test) * 29 scales * probes JVP rows, R_eval: readout rows/s (fp32, no TF32),
  o: per-model overhead (graph capture, held-out loss, 64 samples, checkpoint writes).
Grid: 3 seeds x (24 generalized-t sources + the ball). Requirement: T_grid(S) / N <= H hours * (1 - margin).

  python -B budget.py --rate 50500 --rate-ball 90000 --rate-gent 48000 --eval-rate 17400 --batch 1024 --hours 14
"""
import argparse
import json
import math

import common as C


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--rate', type=float, required=True, help='Gaussian two-core training samples/s')
    p.add_argument('--rate-gent', type=float, required=True, help='generalized-t two-core training samples/s')
    p.add_argument('--rate-ball', type=float, required=True, help='ball (one core) training samples/s')
    p.add_argument('--eval-rate', type=float, required=True); p.add_argument('--eval-rate-ball', type=float)
    p.add_argument('--batch', type=int, required=True); p.add_argument('--overhead', type=float, default=15.)
    p.add_argument('--n-holdout', type=int, default=1000); p.add_argument('--n-test', type=int, default=2000)
    p.add_argument('--probes', type=int, default=16); p.add_argument('--hours', type=float, default=14.)
    p.add_argument('--margin', type=float, default=0.05); p.add_argument('--out', default=str(C.HERE/'budget.json'))
    a = p.parse_args()
    rows = (a.n_holdout+a.n_test)*29*a.probes
    ev2, ev1 = rows/a.eval_rate, rows/(a.eval_rate_ball or a.eval_rate)
    seeds, n_gent, n_gauss, n_ball = 3, 23, 1, 1

    def grid_seconds(S):
        t_gauss = S*a.batch/a.rate+ev2+a.overhead
        t_gent = S*a.batch/a.rate_gent+ev2+a.overhead
        t_ball = S*a.batch/a.rate_ball+ev1+a.overhead
        return seeds*(n_gauss*t_gauss+n_gent*t_gent+n_ball*t_ball), dict(gauss=t_gauss, gent=t_gent, ball=t_ball)
    out = dict(inputs=vars(a), rows_per_model=rows, eval_seconds_two_head=ev2, eval_seconds_ball=ev1, table=[])
    for N in (1, 2, 4, 8):
        limit = a.hours*3600*(1-a.margin)*N
        fixed = grid_seconds(0)[0]
        per_step = grid_seconds(1)[0]-fixed
        S = int(math.floor((limit-fixed)/per_step))
        tot, per = grid_seconds(S)
        out['table'].append(dict(n_gpu=N, steps=S, epochs=S*a.batch/99000, wall_hours=tot/N/3600,
                                 seconds_per_model=per, eval_share=ev2/per['gent']))
    with open(a.out, 'w') as f:
        json.dump(out, f, indent=1)
    for r in out['table']:
        print(f"N={r['n_gpu']}: S={r['steps']} ({r['epochs']:.0f} epochs at batch {a.batch}), wall {r['wall_hours']:.2f} h, "
              f"per model {r['seconds_per_model']['gent']:.0f} s (eval {ev2:.0f} s)")


if __name__ == '__main__':
    main()
