"""Small-lambda denoiser on the spiral: q = y + F(y, c), lambda log-uniform on [1e-5, 1], fresh generator points
every batch, EDM2 learned uncertainty weighting, strict FP32 (TF32 off), whole step in one CUDA graph.

Per-sample loss l = ||q - x||^2 / (D lambda^2); total = mean(l / exp(u(ln lambda)) + u).
Recipe otherwise as the spiral winner: batch 4096, fused AdamW (0.9, 0.999), wd 1e-6, peak LR 3e-4, cosine with
2% warmup to 1% of peak, grad clip 1.0 (core + u jointly), EMA 0.9998 from 75% of steps, evaluation weights = EMA
at the last step.

  --check-data : generator checks against the stored fit set (no training)
  --steps N    : train N steps

  PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 python -B train_slfm.py --name slfm_s0 --seed 0 --steps 200000
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import slfm_common as sc  # noqa: E402

RUNS = sc.HERE/'runs'


def strict_fp32():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')


def lr_table(S, lr, warmup=0.02, final=0.01):
    s = np.arange(1, S + 1, dtype=np.float64)
    W = int(warmup*S)
    prog = np.clip((s - W)/max(S - W, 1), 0, 1)
    m = final + (1 - final)*0.5*(1 + np.cos(np.pi*prog))
    m = np.where(s <= W, m*s/W, m)
    return lr*m


def ema_table(S, decay=0.9998, start=0.75):
    s = np.arange(1, S + 1)
    return np.where(s > int(start*S), 1 - decay, 1.0)


def check_data():
    """(1) numpy generator with the benchmark seed reproduces the stored splits bitwise; (2) the GPU curve function
    at the stored parameters reproduces 10k stored fit points; (3) radius distribution of GPU samples vs fit set."""
    from scipy import stats
    out = {}
    np.random.seed(0)
    s_all = np.random.uniform(1, 100, 102000)
    r = 1/s_all
    c = np.stack([r*np.sin(1/r*s_all), r*np.cos(1/r*s_all)], 1)
    for name, sl in (('train', slice(0, 100000)), ('val', slice(100000, 101000)), ('test', slice(101000, 102000))):
        st = sc.stored_coefficients(name)
        out[f'numpy_seed0_{name}_max_abs_diff_raw'] = float(np.abs(c[sl] - st[:, :2]).max())
        out[f'stored_{name}_other28_max_abs'] = float(np.abs(st[:, 2:]).max())
    sampler = sc.SpiralSampler('cuda')
    fit = sc.fit_points()
    with np.load(sc.HERE/'fit_ids.npz') as z:
        ids = np.asarray(z['fit_ids'])
    sel = np.random.default_rng(1).choice(len(fit), 10000, replace=False)
    # parameter of each stored fit point recovered from its radius (s = 1/r), then the GPU curve at that s
    mean, scale = sc.normalization()
    raw = fit[sel]*scale + mean
    s_hat = 1/np.linalg.norm(raw[:, :2], axis=1)
    g_hat = sampler.curve(torch.as_tensor(s_hat, device='cuda')).cpu().numpy()
    out['fit10k_dist_to_curve_from_radius_max_norm_units'] = float(np.linalg.norm(g_hat - fit[sel], axis=1).max())
    # GPU curve at the exact generator parameters of those points
    s_true = s_all[ids[sel]]
    g_true = sampler.curve(torch.as_tensor(s_true, device='cuda')).cpu().numpy()
    out['fit10k_gpu_curve_at_true_param_max_abs_diff_norm_units'] = float(np.abs(g_true - fit[sel]).max())
    # distribution: radius of 2M fresh GPU samples vs the 99k fit points
    gen = torch.Generator(device='cuda').manual_seed(123)
    xs = sampler.sample(2_000_000, gen).cpu().numpy()
    rad_g = np.linalg.norm(xs[:, :2]*scale + mean[:2], axis=1)
    rad_f = np.linalg.norm(fit[:, :2]*scale + mean[:2], axis=1)
    ks = stats.ks_2samp(rad_g, rad_f)
    out['radius_ks_stat'] = float(ks.statistic); out['radius_ks_pvalue'] = float(ks.pvalue)
    out['fresh_other28_max_abs'] = float(np.abs(xs[:, 2:]).max())
    bins = np.geomspace(0.01, 1, 41)
    hg = np.histogram(rad_g, bins)[0]/len(rad_g); hf = np.histogram(rad_f, bins)[0]/len(rad_f)
    out['radius_hist_max_abs_prob_diff_40logbins'] = float(np.abs(hg - hf).max())
    np.savez(sc.HERE/'data_check_hist.npz', bins=bins, fresh=hg, fit=hf)
    json.dump(out, open(sc.HERE/'data_check.json', 'w'), indent=1)
    print(json.dumps(out, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--name'); p.add_argument('--seed', type=int, default=0)
    p.add_argument('--steps', type=int, default=200000); p.add_argument('--batch', type=int, default=4096)
    p.add_argument('--lr', type=float, default=3e-4); p.add_argument('--wd', type=float, default=1e-6)
    p.add_argument('--clip', type=float, default=1.0)
    p.add_argument('--no-compile', action='store_true')
    p.add_argument('--log-every', type=int, default=2000)
    p.add_argument('--check-data', action='store_true')
    a = p.parse_args()
    strict_fp32()
    if a.check_data:
        return check_data()

    torch.manual_seed(a.seed); torch.cuda.manual_seed(a.seed); np.random.seed(a.seed)
    torch.set_num_threads(2)
    S, B = a.steps, a.batch
    sampler = sc.SpiralSampler('cuda')
    model = sc.SmallLambdaDenoiser().cuda()
    params = list(model.parameters())
    nparams = sum(q.numel() for q in params); ncore = sum(q.numel() for q in model.core.parameters())
    core = model.core if a.no_compile else torch.compile(model.core, dynamic=False)

    lr_t = torch.tensor(a.lr, device='cuda')
    opt = torch.optim.AdamW(params, lr=lr_t, betas=(0.9, 0.999), eps=1e-8, weight_decay=a.wd, fused=True,
                            capturable=True)
    lrs = torch.zeros(S, device='cuda'); emaw = torch.ones(S, device='cuda')
    ema = [q.detach().clone() for q in params]
    step = torch.zeros((), dtype=torch.long, device='cuda')
    tot_losses = torch.zeros(S, device='cuda'); raw_losses = torch.zeros(S, device='cuda')
    bin_sum = torch.zeros(S, 5, device='cuda'); bin_cnt = torch.zeros(S, 5, device='cuda')
    ln10 = math.log(10.)
    bins5 = torch.arange(5, device='cuda')

    def train_step():
        x = sampler.sample(B)                                                     # float64
        loglam = sc.LOG_MIN + (sc.LOG_MAX - sc.LOG_MIN)*torch.rand(B, dtype=torch.float64, device='cuda')
        lam = loglam.exp()
        z = torch.randn(B, sc.D, dtype=torch.float64, device='cuda')
        y = (x + lam[:, None]*z).float()                                          # network input, float32
        base = (y.double() - x).float()                                           # y - x as seen by the network
        c = sc.condition_from_loglam(loglam).float()
        nu = ((loglam - sc.LOG_MIN)/(sc.LOG_MAX - sc.LOG_MIN)).float()
        lam32 = lam.float()
        F = core(y, c)
        l = ((base + F)/lam32[:, None]).square().sum(1)/sc.D                     # ||q - x||^2 / (D lambda^2)
        u = model.u(nu)
        loss = (l/u.exp() + u).mean()
        loss.backward()
        if a.clip > 0:
            torch.nn.utils.clip_grad_norm_(params, a.clip, foreach=True)
        si = step.view(1)
        lr_t.copy_(lrs.index_select(0, si).squeeze(0))
        opt.step()
        diff = torch._foreach_sub(params, ema)
        torch._foreach_mul_(diff, emaw.index_select(0, si).squeeze(0))
        torch._foreach_add_(ema, diff)
        ld = l.detach()
        b = ((loglam - sc.LOG_MIN)/ln10).floor().clamp(0, 4).long()
        oh = (b[:, None] == bins5[None]).float()
        bin_sum.index_copy_(0, si, (oh*ld[:, None]).sum(0, keepdim=True))
        bin_cnt.index_copy_(0, si, oh.sum(0, keepdim=True))
        tot_losses.index_copy_(0, si, loss.detach().view(1))
        raw_losses.index_copy_(0, si, ld.mean().view(1))
        step.add_(1)

    init = [q.detach().clone() for q in params]

    def reset():
        with torch.no_grad():
            for q, q0, e in zip(params, init, ema):
                q.copy_(q0); e.copy_(q0)
            for st in opt.state.values():
                for k, v in st.items():
                    if torch.is_tensor(v):
                        v.zero_()
        step.zero_()
        for t_ in (tot_losses, raw_losses, bin_sum, bin_cnt):
            t_.zero_()
        torch.cuda.synchronize()

    t_c0 = time.time()
    s_ = torch.cuda.Stream(); s_.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_):  # warm-up with lr table = 0 (parameters do not move)
        for _ in range(4):
            opt.zero_grad(set_to_none=True)
            train_step()
            step.zero_()
    torch.cuda.current_stream().wait_stream(s_)
    g = torch.cuda.CUDAGraph()
    opt.zero_grad(set_to_none=True)
    with torch.cuda.graph(g):
        train_step()
    torch.cuda.synchronize()
    reset()
    compile_seconds = time.time() - t_c0
    lrs[:] = torch.as_tensor(lr_table(S, a.lr), dtype=torch.float32, device='cuda')
    emaw[:] = torch.as_tensor(ema_table(S), dtype=torch.float32, device='cuda')

    out = RUNS/a.name; out.mkdir(parents=True, exist_ok=True)
    nu_grid = torch.linspace(0, 1, 101, device='cuda')
    u_log, u_steps = [], []
    print(f'{a.name}: params {nparams} (core {ncore}), steps {S}, batch {B}, compile/capture {compile_seconds:.1f}s',
          flush=True)
    torch.cuda.synchronize(); t0 = time.time()
    for i in range(S):
        g.replay()
        if (i + 1) % a.log_every == 0 or i + 1 == S:
            torch.cuda.synchronize()
            lo = max(0, i + 1 - a.log_every)
            seg_t = tot_losses[lo:i+1].mean().item(); seg_r = raw_losses[lo:i+1].mean().item()
            bs = (bin_sum[lo:i+1].sum(0)/bin_cnt[lo:i+1].sum(0)).tolist()
            with torch.no_grad():
                uu = model.u(nu_grid)
            u_log.append(uu.cpu().numpy()); u_steps.append(i + 1)
            print(f'  step {i+1}/{S}  total {seg_t:.4f}  l {seg_r:.4g}  l by decade ' +
                  ' '.join(f'{v:.4g}' for v in bs) + f'  u[1e-5,1e-3,1e-1,1] ' +
                  ' '.join(f'{uu[j].item():.2f}' for j in (0, 40, 80, 100)) +
                  f'  lr {lrs[i].item():.2e}  {time.time()-t0:.0f}s  mem {torch.cuda.max_memory_allocated()/2**20:.0f}MiB',
                  flush=True)
            if not (math.isfinite(seg_t) and math.isfinite(seg_r)):
                raise FloatingPointError('non-finite loss')
    torch.cuda.synchronize(); train_seconds = time.time() - t0

    evalm = sc.SmallLambdaDenoiser().cuda()
    final_state = {k: v.detach().clone().cpu() for k, v in model.state_dict().items()}
    with torch.no_grad():
        for q, e in zip(evalm.parameters(), ema):
            q.copy_(e)
    res = dict(name=a.name, args=vars(a), params=nparams, core_params=ncore, steps=S, train_seconds=train_seconds,
               steps_per_s=S/train_seconds, compile_seconds=compile_seconds,
               max_mem_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
               max_mem_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
               train_total_last2000=float(tot_losses[S-2000:].mean().item()),
               train_l_last2000=float(raw_losses[S-2000:].mean().item()))
    mean, scale = sc.normalization()
    ck = dict(args=vars(a), ema_state={k: v.cpu() for k, v in evalm.state_dict().items()}, final_state=final_state,
              normalization=dict(mean=mean, scale=scale),
              parametrization='q = y + core(y, 999 (ln lam - ln 1e-5)/(0 - ln 1e-5)); u = EDM2 log-variance net')
    torch.save(ck, out/'model.pt')
    np.savez_compressed(out/'train_log.npz', total=tot_losses.cpu().numpy(), l=raw_losses.cpu().numpy(),
                        bin_sum=bin_sum.cpu().numpy(), bin_cnt=bin_cnt.cpu().numpy(), u=np.stack(u_log),
                        u_steps=np.asarray(u_steps), nu_grid=nu_grid.cpu().numpy(), lr=lrs.cpu().numpy())
    json.dump(res, open(out/'result.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != 'args'}), flush=True)


if __name__ == '__main__':
    main()
