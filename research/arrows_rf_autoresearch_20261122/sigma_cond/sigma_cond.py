"""Student nu noise with latent-scale conditioning, Arrows, same recipe as grid v2.

Student noise with unit coordinate variance: Z = c G / sqrt(W), c = sqrt((nu-2)/nu), G ~ N(0, I_D), W = chi2_nu / nu
(integer nu: W = mean of nu squared standard normals). With lam = (1-t)/t and t = 0.001 + 0.999 u (u ~ U(0,1), as train.py),
Y_t / t = X + lam Z = X + sigma G with sigma = lam c / sqrt(W). The network is conditioned on sigma instead of lam:
each pair is trained as a Gaussian rectified-flow pair at t' = 1/(1+sigma) (sigma clamped to <= 999 = CONDITION):
input t' X + (1-t') G, targets X - G (velocity) and G (Gaussian kernel score).
=> exactly the Gaussian cell of grid v2 (pixel_gent, src [2, inf] == Gaussian pixel analytic part) with a different
time sampler; the marginal corruption per pair is exactly Student nu. Readout: grid.readout_eval for the Gaussian cell
(29 scales = sigma values, Full selected on holdout), Gaussian samples.
  python -B sigma_cond.py --nu 5 --seed 0 -> runs/b2_n<nu>_sigma/seed<seed>/{model.pt, result.json, curves.npz, ...}
"""
import argparse, datetime as dt, json, math, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
H = Path(__file__).resolve().parent; A = H.parent
sys.path.insert(0, str(A))
import common as C
import model_gp as MG
MG.patch()
import train as TR
import grid as G
from grid_v2 import sample_src


def train_sigma(a, data, nu):
    dev = 'cuda'
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    out = Path(a.out)/a.name; out.mkdir(parents=True, exist_ok=True)
    fit = data['fit'].contiguous(memory_format=torch.channels_last)
    N = len(fit); arch = json.loads(a.arch)
    model = C.build(arch, a.seed).to(dev); model.fit_prior(data['fit'])
    model = model.to(memory_format=torch.channels_last)
    params = [p for p in model.parameters() if p.requires_grad]
    ema = [p.detach().clone() for p in params]
    fwd = torch.compile(model)
    g = torch.Generator(device=dev); g.manual_seed(a.seed)
    TR._GENS.clear(); TR._GENS.append(g)
    B, D = a.batch, 3*32*32
    lo, hi = C.TIME_MIN, C.TIME_MAX
    c = math.sqrt((nu-2)/nu); nu_i = int(nu); assert nu_i == nu
    smax = float(C.CONDITION)

    def step_fn():
        idx = torch.randint(N, (B,), device=dev, generator=g)
        u = torch.rand(B, device=dev, generator=g)
        z = torch.randn(B, D, device=dev, generator=g)
        w = torch.randn(B, nu_i, device=dev, generator=g).square().mean(1)
        t = lo+(hi-lo)*u
        sig = ((1-t)/t*c/w.sqrt()).clamp(max=smax)
        tp = 1/(1+sig)
        x = fit[idx]; tt = tp[:, None, None, None]; nz = z.view(B, 3, 32, 32)
        y = (tt*x+(1-tt)*nz).contiguous(memory_format=torch.channels_last)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            v, s = fwd(y, tp)
            lv = (v.float()-(x-nz)).square().mean()
            ls = (s.float()-nz).square().mean()
        return lv, ls
    losses = np.zeros((a.steps, 2), np.float32)
    return TR._train_graph(a, model, params, ema, step_fn, out, arch, losses, print)


def main():
    p = argparse.ArgumentParser(); p.add_argument('--nu', type=float, default=5); p.add_argument('--seed', type=int, default=0)
    p.add_argument('--steps', type=int); p.add_argument('--n-test', type=int, default=2000)
    a = p.parse_args()
    import torch._dynamo
    torch._dynamo.config.cache_size_limit = 256; torch._dynamo.config.accumulated_cache_size_limit = 4096
    recipe = json.loads((A/'recipe_grid_v2.json').read_text())
    base_arch = json.loads(recipe['train']['arch'])
    arch = {**base_arch, 'precond': 'pixel_gent', 'src': ['2', 'inf']}
    nus = f"{a.nu:g}"
    d = H/'runs'/f'b2_n{nus}_sigma'/f'seed{a.seed}'; d.mkdir(parents=True, exist_ok=True)
    data = C.datasets('cuda')
    traw, tlid = C.load_split('test')
    test_x = C.to_model(traw[:a.n_test]); test_y = tlid[:a.n_test].astype(np.float64)
    args = SimpleNamespace(**{**TR.DEFAULTS, **recipe['train'], 'arch': json.dumps(arch), 'name': '.', 'out': str(d),
                              'seed': a.seed, 'beta': '2', 'nu': 'inf', 'graph': True, 'log_every': 2000})
    if a.steps:
        args.steps = a.steps
    t0 = time.time()
    model, info = train_sigma(args, data, a.nu)
    C.sample = lambda m, n, steps=100, seed=0: sample_src(m, n, '2', 'inf', steps=steps, seed=seed)
    job = dict(seed=a.seed, beta='2', nu='inf', rel=f'b2_n{nus}_sigma/seed{a.seed}', time_sampler=f'student nu={nus} latent scale')
    res = G.readout_eval(model, data, test_x, test_y, False, 16, d, job)
    res.update(job=job, train=info, seconds_total=time.time()-t0,
               method='Student noise, network conditioned on latent sigma = lam c / sqrt(W); Gaussian-RF pair at t = 1/(1+sigma)')
    (d/'result.json').write_text(json.dumps(res, indent=1, default=float))
    (d/'DONE').write_text(dt.datetime.utcnow().isoformat()+'Z\n')
    print(f"done {time.time()-t0:.0f}s lambda* {res['selected_lambda']:.3g} test Full {res['test_full_mae']:.3f} Resp {res['test_response_mae']:.3f}", flush=True)


if __name__ == '__main__':
    main()
