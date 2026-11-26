"""Train one two-head rectified flow (velocity + kernel score) on Arrows; optionally evaluate on the selection images.

Fixed math (common.py docstring): Y_t = t X + (1-t) Z, t = 0.001 + 0.999 u, loss = mean (v - (X - Z))^2 +
mean (s - psi(Z))^2; Z from models.native_gent / safe_noise (Gaussian cell: Z = the normal draw, psi(Z) = Z;
ball: velocity only). Free: architecture, optimizer, schedule, batch, steps, EMA, precision, compile.

  python -B train.py --name base --arch '{"kind":"frozen","width":32}' --steps 20000 --batch 4096 --eval
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

import common as C

C.frozen_path()
sys_path_gent = str(C.REPO/'paper/notes/prior_pointiness_20261119/gent_grid_winner')
import sys  # noqa: E402
if sys_path_gent not in sys.path:
    sys.path.insert(0, sys_path_gent)
from models.native_gent import kernel_score, is_ball, is_gaussian  # noqa: E402
from safe_noise import safe_gent_noise                               # noqa: E402


def lr_at(s, S, peak, warm_frac, final_ratio):
    W = int(warm_frac*S)
    if W and s <= W:
        m = s/W
        prog = 0.
    else:
        m = 1.
        prog = min(max((s-W)/max(S-W, 1), 0.), 1.)
    return peak*m*(final_ratio+(1-final_ratio)*0.5*(1+math.cos(math.pi*prog)))


def parse_shape(v):
    return math.inf if str(v) == 'inf' else float(v)


def _log(*x):
    print(*x, flush=True)


DEFAULTS = dict(steps=20000, batch=256, lr=3e-4, beta2=0.999, warmup=0.02, final_ratio=0.01, ema_decay=0.9998,
                ema_start=0.75, wd=1e-6, clip=1.0, bf16=True, compile=True, channels_last=True, graph=True,
                seed=0, beta='2', nu='inf', log_every=500, budget_seconds=None)


def train(a, data=None, log=_log):
    dev = 'cuda'
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    out = Path(a.out)/a.name
    out.mkdir(parents=True, exist_ok=True)
    data = data or C.datasets(dev)
    fit = data['fit']
    if a.channels_last:
        fit = fit.contiguous(memory_format=torch.channels_last)
    N = len(fit)
    arch = json.loads(a.arch)
    beta, nu = parse_shape(a.beta), parse_shape(a.nu)
    gauss, ball = is_gaussian(beta, nu), is_ball(beta, nu)
    model = C.build(arch, a.seed).to(dev)
    model.fit_prior(data['fit'])
    if ball:
        model.s.requires_grad_(False)
    if a.channels_last:
        model = model.to(memory_format=torch.channels_last)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, a.beta2), eps=1e-8, weight_decay=a.wd, fused=True)
    ema = [p.detach().clone() for p in params]
    if ball:
        fwd_v = torch.compile(model.v) if a.compile else model.v
    fwd = torch.compile(model) if a.compile else model
    g = torch.Generator(device=dev); g.manual_seed(a.seed)
    _GENS.clear(); _GENS.append(g)
    S, B = a.steps, a.batch
    E = int(a.ema_start*S)
    D = 3*32*32
    lo, hi = C.TIME_MIN, C.TIME_MAX
    dtype = torch.bfloat16 if a.bf16 else torch.float32

    def step_fn():
        idx = torch.randint(N, (B,), device=dev, generator=g)
        u = torch.rand(B, device=dev, generator=g)
        z = torch.randn(B, D, device=dev, generator=g)
        if gauss:
            noise, psi = z, z
        else:
            noise = safe_gent_noise(z, beta, nu, g)
            psi = None if ball else kernel_score(noise, beta, nu)
        x = fit[idx]
        t = lo+(hi-lo)*u
        tt = t[:, None, None, None]
        nz = noise.view(B, 3, 32, 32)
        y = tt*x+(1-tt)*nz
        if a.channels_last:
            y = y.contiguous(memory_format=torch.channels_last)
        with torch.autocast('cuda', dtype=dtype, enabled=a.bf16):
            if ball:
                v = fwd_v(y, t)
                lv = (v.float()-(x-nz)).square().mean()
                ls = torch.zeros((), device=dev)
            else:
                v, s = fwd(y, t)
                lv = (v.float()-(x-nz)).square().mean()
                ls = (s.float()-psi.view(B, 3, 32, 32)).square().mean()
        return lv, ls

    losses = np.zeros((S, 2), np.float32)
    if a.graph:
        return _train_graph(a, model, params, ema, step_fn, out, arch, losses, log)+(data,)
    buf = torch.zeros(a.log_every, 2, device=dev)
    t_start = time.time(); t_compile = None
    for s in range(1, S+1):
        lr = lr_at(s, S, a.lr, a.warmup, a.final_ratio)
        for pg in opt.param_groups:
            pg['lr'] = lr
        lv, ls = step_fn()
        opt.zero_grad(set_to_none=True)
        (lv+ls).backward()
        torch.nn.utils.clip_grad_norm_(params, a.clip, foreach=True)
        opt.step()
        with torch.no_grad():
            if s <= E:
                torch._foreach_copy_(ema, [p.detach() for p in params])
            else:
                torch._foreach_lerp_(ema, [p.detach() for p in params], 1-a.ema_decay)
            buf[(s-1) % a.log_every, 0] = lv.detach(); buf[(s-1) % a.log_every, 1] = ls.detach()
        if s == 10:
            torch.cuda.synchronize(); t_compile = time.time()-t_start; t_train0 = time.time()
        if s % a.log_every == 0 or s == S:
            k = (s-1) % a.log_every+1
            arr = buf[:k].cpu().numpy(); losses[s-k:s] = arr
            el = time.time()-t_train0 if s > 10 else 0
            log(f'{a.name} step {s}/{S} lv {arr[:,0].mean():.5f} ls {arr[:,1].mean():.5f} lr {lr:.2e} '
                f'{(s-10)/max(el,1e-9):.1f} it/s')
            if not np.isfinite(arr).all():
                raise FloatingPointError('non-finite loss')
    torch.cuda.synchronize()
    train_s = time.time()-t_train0
    raw = {k: v.detach().clone() for k, v in model.state_dict().items()}
    with torch.no_grad():
        for p, e in zip(params, ema):
            p.copy_(e)
    ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    info = dict(name=a.name, arch=arch, args=vars(a), params=C.nparams(model), steps=S, batch=B,
                train_seconds=train_s, compile_seconds=t_compile, steps_per_s=(S-10)/train_s,
                samples_per_s=(S-10)*B/train_s, final_loss_last1k=losses[-1000:].mean(0).tolist(),
                peak_mem_gib=torch.cuda.max_memory_allocated()/2**30)
    torch.save(dict(ema=ema_state, raw=raw, arch=arch, info=info), out/'model.pt')
    np.save(out/'losses.npy', losses)
    (out/'train.json').write_text(json.dumps(info, indent=1))
    log(json.dumps({k: info[k] for k in ('name', 'params', 'train_seconds', 'steps_per_s', 'samples_per_s', 'final_loss_last1k')}))
    model.load_state_dict(ema_state)
    return model, info, data


def _finish(a, model, params, ema, out, arch, losses, train_s, t_compile, log):
    S, B = a.steps, a.batch
    raw = {k: v.detach().clone() for k, v in model.state_dict().items()}
    with torch.no_grad():
        for p, e in zip(params, ema):
            p.copy_(e)
    ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    info = dict(name=a.name, arch=arch, args=vars(a), params=C.nparams(model), steps=S, batch=B,
                train_seconds=train_s, compile_seconds=t_compile, steps_per_s=S/train_s,
                samples_per_s=S*B/train_s, final_loss_last1k=losses[-1000:].mean(0).tolist(),
                peak_mem_gib=torch.cuda.max_memory_allocated()/2**30)
    torch.save(dict(ema=ema_state, raw=raw, arch=arch, info=info), out/'model.pt')
    np.save(out/'losses.npy', losses)
    (out/'train.json').write_text(json.dumps(info, indent=1))
    log(json.dumps({k: info[k] for k in ('name', 'params', 'train_seconds', 'steps_per_s', 'samples_per_s', 'final_loss_last1k')}))
    model.load_state_dict(ema_state)
    return model, info


def _train_graph(a, model, params, ema, step_fn, out, arch, losses, log):
    """Whole step (draws, forward, backward, clip, AdamW, LR lookup, EMA, loss record) in one CUDA graph."""
    dev = 'cuda'
    budget = getattr(a, 'budget_seconds', None)
    Smax = a.steps if not budget else 2_000_000

    def tables(S):
        st = np.arange(1, S+1)
        W = int(a.warmup*S)
        prog = np.clip((st-W)/max(S-W, 1), 0, 1)
        m = a.final_ratio+(1-a.final_ratio)*0.5*(1+np.cos(np.pi*prog))
        if W:
            m = np.where(st <= W, m*st/W, m)
        E = int(a.ema_start*S)
        return a.lr*m, np.where(st > E, 1-a.ema_decay, 1.0)
    ema_tab = torch.ones(Smax, device=dev)
    lr_t = torch.tensor(0.0, device=dev)
    opt = torch.optim.AdamW(params, lr=lr_t, betas=(0.9, a.beta2), eps=1e-8, weight_decay=a.wd, fused=True,
                            capturable=True)
    step = torch.zeros((), dtype=torch.long, device=dev)
    lbuf = torch.zeros(Smax, 2, device=dev)
    lr_cur = torch.zeros(Smax, device=dev)

    def full_step():
        lv, ls = step_fn()
        (lv+ls).backward()
        grads = [p.grad for p in params]
        tot = torch.stack(torch._foreach_norm(grads)).square().sum().sqrt()
        coef = (a.clip/(tot+1e-6)).clamp(max=1.0)
        torch._foreach_mul_(grads, coef)
        si = step.view(1)
        lr_t.copy_(lr_cur.index_select(0, si).squeeze(0))
        opt.step()
        w = ema_tab.index_select(0, si).squeeze(0)
        diff = torch._foreach_sub([p.detach() for p in params], ema)
        torch._foreach_mul_(diff, w)
        torch._foreach_add_(ema, diff)
        lbuf.index_copy_(0, si, torch.stack([lv.detach(), ls.detach()]).view(1, 2))
        step.add_(1)

    init = [p.detach().clone() for p in params]
    t0 = time.time()
    s_ = torch.cuda.Stream(); s_.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_):
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            full_step(); step.zero_()
    torch.cuda.current_stream().wait_stream(s_)
    graph = torch.cuda.CUDAGraph()
    for g_ in _GENS:
        graph.register_generator_state(g_)
    opt.zero_grad(set_to_none=True)
    with torch.cuda.graph(graph):
        full_step()
    torch.cuda.synchronize()
    def reset():
        with torch.no_grad():
            for p, p0, e in zip(params, init, ema):
                p.copy_(p0); e.copy_(p0)
            for st in opt.state.values():
                for v in st.values():
                    if torch.is_tensor(v):
                        v.zero_()
            step.zero_(); lbuf.zero_()
        torch.cuda.synchronize()
    reset()
    if budget:
        for _ in range(10):
            graph.replay()
        torch.cuda.synchronize(); tb = time.time()
        for _ in range(40):
            graph.replay()
        torch.cuda.synchronize()
        rate = 40/(time.time()-tb)
        a.steps = int(budget*rate)
        reset()
    S = a.steps
    lt, et = tables(S)
    lr_tab = torch.as_tensor(lt, dtype=torch.float32, device=dev)
    lr_cur[:S].copy_(lr_tab); ema_tab[:S].copy_(torch.as_tensor(et, dtype=torch.float32, device=dev))
    torch.cuda.synchronize()
    t_compile = time.time()-t0
    log(f'{a.name}: S = {S} steps, batch {a.batch}, capture {t_compile:.1f}s')
    t1 = time.time()
    for i in range(S):
        graph.replay()
        N = i+1
        if N % a.log_every == 0 or N == S:
            arr = lbuf[max(0, N-a.log_every):N].cpu().numpy()
            el = time.time()-t1
            log(f'{a.name} step {N}/{S} lv {arr[:,0].mean():.5f} ls {arr[:,1].mean():.5f} lr {lr_tab[i].item():.2e} '
                f'{N/el:.1f} it/s')
            if not np.isfinite(arr).all():
                raise FloatingPointError('non-finite loss')
    torch.cuda.synchronize()
    train_s = time.time()-t1
    losses = lbuf[:S].cpu().numpy()
    return _finish(a, model, params, ema, out, arch, losses, train_s, t_compile, log)


_GENS = []


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--name', required=True); p.add_argument('--out', default=str(C.HERE/'runs'))
    p.add_argument('--arch', required=True)
    p.add_argument('--steps', type=int, default=20000); p.add_argument('--batch', type=int, default=256)
    p.add_argument('--lr', type=float, default=3e-4); p.add_argument('--beta2', type=float, default=0.999)
    p.add_argument('--warmup', type=float, default=0.02); p.add_argument('--final-ratio', type=float, default=0.01)
    p.add_argument('--ema-decay', type=float, default=0.9998); p.add_argument('--ema-start', type=float, default=0.75)
    p.add_argument('--wd', type=float, default=1e-6); p.add_argument('--clip', type=float, default=1.0)
    p.add_argument('--bf16', action='store_true'); p.add_argument('--compile', action='store_true')
    p.add_argument('--channels-last', action='store_true'); p.add_argument('--graph', action='store_true')
    p.add_argument('--seed', type=int, default=0); p.add_argument('--beta', default='2'); p.add_argument('--nu', default='inf')
    p.add_argument('--log-every', type=int, default=500); p.add_argument('--budget-seconds', type=float)
    p.add_argument('--eval', action='store_true'); p.add_argument('--probes', type=int, default=16)
    a = p.parse_args()
    model, info, data = train(a)[:3]
    if a.eval:
        import evaluate
        evaluate.evaluate(model, data, Path(a.out)/a.name, probes=a.probes)


if __name__ == '__main__':
    main()
