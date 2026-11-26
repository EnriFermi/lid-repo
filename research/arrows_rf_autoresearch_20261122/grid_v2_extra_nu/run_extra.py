"""Grid v2 recipe (lambda-conditioned, corrected per-noise analytic part pixel_gent, src [beta, nu]) for extra Student nu > 30.
Same job body as grid_v2.py (train with recipe_grid_v2.json, grid.readout_eval on 29 scales, holdout selection by Full,
2000 test images, 64 samples from the cell's own law, s_d per k), one (beta, nu, seed) per process.
  python -B run_extra.py --nu 100 --seed 0 -> runs/b2_n100/seed0/{model.pt, result.json, curves.npz, ...}
"""
import argparse, datetime as dt, json, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
H = Path(__file__).resolve().parent; A = H.parent
sys.path.insert(0, str(A))
import common as C
import grid_v2 as GV          # applies MG.patch()
import grid as G
import train as TR


def main():
    p = argparse.ArgumentParser(); p.add_argument('--nu', required=True); p.add_argument('--beta', default='2')
    p.add_argument('--seed', type=int, default=0); p.add_argument('--n-test', type=int, default=2000)
    a = p.parse_args()
    import torch._dynamo
    torch._dynamo.config.cache_size_limit = 256; torch._dynamo.config.accumulated_cache_size_limit = 4096
    recipe = json.loads((A/'recipe_grid_v2.json').read_text())
    base_arch = json.loads(recipe['train']['arch'])
    j = dict(seed=a.seed, beta=a.beta, nu=a.nu, rel=f'b{a.beta}_n{a.nu}/seed{a.seed}')
    d = H/'runs'/j['rel']; d.mkdir(parents=True, exist_ok=True)
    data = C.datasets('cuda')
    traw, tlid = C.load_split('test')
    test_x = C.to_model(traw[:a.n_test]); test_y = tlid[:a.n_test].astype(np.float64)
    t0 = time.time()
    arch = {**base_arch, 'precond': 'pixel_gent', 'src': [a.beta, a.nu]}
    args = SimpleNamespace(**{**TR.DEFAULTS, **recipe['train'], 'arch': json.dumps(arch), 'name': '.', 'out': str(d),
                              'seed': a.seed, 'beta': a.beta, 'nu': a.nu, 'graph': True, 'log_every': 2000})
    model, info, _ = TR.train(args, data=data)
    hold = {}

    def sampler(m, n, steps=100, seed=0):
        hold['y'] = GV.sample_src(m, n, a.beta, a.nu, steps=steps, seed=seed)
        return hold['y']
    C.sample = sampler
    res = G.readout_eval(model, data, test_x, test_y, False, 16, d, j)
    raw = C.to_raw(hold['y']); cnt = C.count_arrows(raw)
    res['samples'] = dict(source='own noise law', n=len(cnt), finite=bool(np.isfinite(raw).all()),
                          count_hist=np.bincount(np.clip(cnt, 0, 8), minlength=9).tolist(),
                          empty_frac=float((cnt == 0).mean()), mean_count=float(cnt.mean()))
    res['s_d'] = {int(k): GV.s_d(a.beta, a.nu, 6*k) for k in range(1, 5)}
    res.update(job=j, train=info, seconds_total=time.time()-t0, analytic_part='gent_posterior.analytic (cell noise law)')
    (d/'result.json').write_text(json.dumps(res, indent=1, default=float))
    (d/'DONE').write_text(dt.datetime.utcnow().isoformat()+'Z\n')
    print(f"[{dt.datetime.utcnow():%H:%M}] {j['rel']} done {time.time()-t0:.0f}s lambda* {res['selected_lambda']:.3g} "
          f"Full {res['test_full_mae']:.3f} Resp {res['test_response_mae']:.3f}", flush=True)


if __name__ == '__main__':
    main()
