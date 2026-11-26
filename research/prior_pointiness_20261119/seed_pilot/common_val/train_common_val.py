"""Canonical spiral RF recipe with the holdout loss of ALL seeds measured on the SAME validation draws during training.

Copy of paper/notes/spiral_autoresearch_20261120/train.py (whole-step CUDA graph; canonical architecture and recipe
with --arch canonical --batch 256 --lr 2e-4 --schedule canonical --ema-decay 0.999 --ema-start 120000, FP32) plus,
every --val-every steps, the holdout FM loss of the current raw weights (and of the EMA weights once EMA has started)
on fixed draw sets that do not depend on the training seed:
  V0..V4 : five protocol-style sets, one (t, z) per holdout point, t ~ U[0.001, 1], z ~ N(0, I_30), CPU generators
           seeded 1_000_003 + j (the protocol's own sets are CUDA-generated, so they are not bitwise these);
  K64    : the autoresearch common set (64 draws per point, common.EVAL_SEED).
Loss = mean over the 30 coordinates of (v(x_t, 999 t) - (x - z))^2, averaged over the draws of a set.
Writes <out>/<name>/val_curve.json.

  cd /home/coder/project/lid-repo && PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=0 \
    .venv/bin/python -B paper/notes/prior_pointiness_20261119/seed_pilot/common_val/train_common_val.py \
    --name canon_s0 --seed 0 --arch canonical --steps 128000
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn

sys.path.insert(0, '/home/coder/project/lid-repo/paper/notes/spiral_autoresearch_20261120')
import common  # noqa: E402
from models.point_residual_field import PointResidualCore  # noqa: E402

RUNS = Path(__file__).resolve().parent/'runs'


# ----------------------------------------------------------------------------------------------- architecture
class Block(nn.Module):
    """Canonical ConditionedResidualBlock, with optional hidden expansion and modulation scale."""

    def __init__(self, width, cond, mult=1, mod_scale=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.modulation = nn.Linear(cond, 2*width)
        self.first = nn.Linear(width, mult*width); self.second = nn.Linear(mult*width, width)
        nn.init.zeros_(self.second.weight); nn.init.zeros_(self.second.bias)
        self.mod_scale = mod_scale

    def forward(self, x, c):
        gain, bias = self.modulation(c).chunk(2, 1)
        h = self.norm(x)*(1 + self.mod_scale*gain) + self.mod_scale*bias
        return x + self.second(nn.functional.silu(self.first(nn.functional.silu(h))))


class Core(nn.Module):
    """PointResidualCore generalisation. Options (all internal to the network; output = velocity):
    time_feature: '999t' (canonical sinusoid of the given condition 999 t) or 'both' (also sinusoid of
                  log((1 - t)/t), i.e. of log lambda, at 32 log-spaced frequencies);
    in_scale:     'none' (canonical) or 'unit' (x_t / sqrt(t^2 + (1 - t)^2): input of ~unit variance);
    out_norm:     LayerNorm before the output layer;
    film_skip:    add diag(a(t)) x_t with a(t) = Linear(time embedding) (a learned, time-gated linear path)."""

    def __init__(self, dim, width=512, blocks=4, cond=128, mult=1, mod_scale=0.1, time_feature='999t',
                 in_scale='none', out_norm=False, film_skip=False):
        super().__init__()
        self.register_buffer('freq', torch.exp(-math.log(10000)*torch.arange(cond//2)/(cond//2 - 1)))
        self.time_feature, self.in_scale = time_feature, in_scale
        n_in = cond + (64 if time_feature == 'both' else 0)
        if time_feature == 'both':
            self.register_buffer('lfreq', torch.exp(torch.linspace(math.log(0.05), math.log(8.0), 32)))
        self.condition = nn.Sequential(nn.Linear(n_in, cond), nn.SiLU(), nn.Linear(cond, cond))
        self.input = nn.Linear(dim, width)
        self.blocks = nn.ModuleList(Block(width, cond, mult, mod_scale) for _ in range(blocks))
        self.out_norm = nn.LayerNorm(width) if out_norm else None
        self.output = nn.Linear(width, dim)
        nn.init.zeros_(self.output.weight); nn.init.zeros_(self.output.bias)
        self.skip = None
        if film_skip:
            self.skip = nn.Linear(cond, dim); nn.init.zeros_(self.skip.weight); nn.init.zeros_(self.skip.bias)

    def forward(self, x, condition):
        a = condition[:, None]*self.freq
        feats = [a.sin(), a.cos()]
        t = condition/999
        if self.time_feature == 'both':
            ll = torch.log((1 - t).clamp_min(1e-6)/t.clamp_min(1e-6))[:, None]*self.lfreq
            feats += [ll.sin(), ll.cos()]
        c = self.condition(torch.cat(feats, 1))
        xin = x if self.in_scale == 'none' else x*torch.rsqrt(t*t + (1 - t)**2)[:, None]
        h = self.input(xin)
        for b in self.blocks:
            h = b(h, c)
        if self.out_norm is not None:
            h = self.out_norm(h)
        out = self.output(nn.functional.silu(h))
        if self.skip is not None:
            out = out + self.skip(c)*x
        return out


def build(a, dim):
    if a.arch == 'canonical':
        return PointResidualCore(dim, 512)
    return Core(dim, a.width, a.blocks, a.cond, a.mult, a.mod_scale, a.time_feature, a.in_scale, a.out_norm,
                a.film_skip)


# ----------------------------------------------------------------------------------------------- schedules
def lr_table(a, S):
    s = np.arange(1, S + 1, dtype=np.float64)
    r = a.final_lr_ratio
    W = int(a.warmup*S) if a.warmup < 1 else int(a.warmup)
    if a.schedule == 'canonical':  # constant, cosine over the last decay_steps to r (training.py terminal_cosine_v1)
        D = int(a.decay*S) if a.decay < 1 else int(a.decay)
        prog = np.clip((s - (S - D))/D, 0, None)
        m = r + (1 - r)*0.5*(1 + np.cos(np.pi*np.minimum(prog, 1)))
    elif a.schedule == 'cosine':
        prog = np.clip((s - W)/max(S - W, 1), 0, 1)
        m = r + (1 - r)*0.5*(1 + np.cos(np.pi*prog))
    elif a.schedule == 'linear':
        prog = np.clip((s - W)/max(S - W, 1), 0, 1)
        m = r + (1 - r)*(1 - prog)
    elif a.schedule == 'wsd':  # warmup, stable, linear decay over the last `decay` fraction to r
        D = int(a.decay*S) if a.decay < 1 else int(a.decay)
        prog = np.clip((s - (S - D))/D, 0, 1)
        m = r + (1 - r)*(1 - prog)
    else:
        raise ValueError(a.schedule)
    if W:
        m = np.where(s <= W, m*s/W, m)
    return a.lr*m


def ema_table(a, S):
    """Per-step EMA interpolation weight w (ema <- ema + w (p - ema)); w = 1 before the EMA starts."""
    if a.ema_decay <= 0:
        return np.ones(S)
    start = int(a.ema_start*S) if a.ema_start < 1 else int(a.ema_start)
    s = np.arange(1, S + 1)
    return np.where(s > start, 1 - a.ema_decay, 1.0)


def sample_t(a, n, gen=None):
    u = torch.rand(n, device='cuda')
    lo, hi = common.TIME_MIN, common.TIME_MAX
    if a.tsample == 'uniform':
        return lo + (hi - lo)*u, None
    if a.tsample == 'hi':  # mixture: (1 - p) uniform + p with 1 - t = (1 - lo) u^k (mass near t = 1)
        u2 = torch.rand(n, device='cuda')
        th = 1 - (1 - lo)*u2**a.tk
        t = torch.where(torch.rand(n, device='cuda') < a.tp, th, lo + (hi - lo)*u)
        return t, None
    if a.tsample == 'ends':  # mixture: uniform, near 1 (power tk) and near 0 (power tk)
        u2 = torch.rand(n, device='cuda'); k = torch.rand(n, device='cuda')
        th = 1 - (1 - lo)*u2**a.tk
        tl = lo + (hi - lo)*u2**a.tk
        t = torch.where(k < a.tp, th, torch.where(k < 2*a.tp, tl, lo + (hi - lo)*u))
        return t, None
    raise ValueError(a.tsample)


# ----------------------------------------------------------------------------------------------- training
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--name', required=True); p.add_argument('--seed', type=int, default=0)
    p.add_argument('--arch', default='custom', choices=['canonical', 'custom'])
    p.add_argument('--width', type=int, default=512); p.add_argument('--blocks', type=int, default=4)
    p.add_argument('--cond', type=int, default=128); p.add_argument('--mult', type=int, default=1)
    p.add_argument('--mod-scale', type=float, default=0.1)
    p.add_argument('--time-feature', default='999t', choices=['999t', 'both'])
    p.add_argument('--in-scale', default='none', choices=['none', 'unit'])
    p.add_argument('--out-norm', action='store_true'); p.add_argument('--film-skip', action='store_true')
    p.add_argument('--batch', type=int, default=256)
    p.add_argument('--lr', type=float, default=2e-4); p.add_argument('--wd', type=float, default=1e-6)
    p.add_argument('--beta1', type=float, default=0.9); p.add_argument('--beta2', type=float, default=0.999)
    p.add_argument('--eps', type=float, default=1e-8)
    p.add_argument('--clip', type=float, default=1.0)
    p.add_argument('--schedule', default='canonical', choices=['canonical', 'cosine', 'linear', 'wsd'])
    p.add_argument('--warmup', type=float, default=0); p.add_argument('--decay', type=float, default=8000)
    p.add_argument('--final-lr-ratio', type=float, default=0.01)
    p.add_argument('--ema-decay', type=float, default=0.999); p.add_argument('--ema-start', type=float, default=120000)
    p.add_argument('--tsample', default='uniform', choices=['uniform', 'hi', 'ends'])
    p.add_argument('--tp', type=float, default=0.2); p.add_argument('--tk', type=float, default=3.0)
    p.add_argument('--tf32', action='store_true'); p.add_argument('--compile', action='store_true')
    p.add_argument('--steps', type=int); p.add_argument('--budget', type=float); p.add_argument('--rate', type=float)
    p.add_argument('--measure', type=int, default=0)
    p.add_argument('--log-every', type=int, default=2000)
    p.add_argument('--val-every', type=int, default=500)
    a = p.parse_args()

    torch.manual_seed(a.seed); torch.cuda.manual_seed(a.seed); np.random.seed(a.seed)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = a.tf32; torch.backends.cudnn.allow_tf32 = a.tf32
    SMAX = 6_000_000  # table length fixed at capture time; the run uses the first S entries
    cell = common.load_cell(load_test=not a.measure)
    fit = torch.as_tensor(cell['fit'], dtype=torch.float32, device='cuda')
    N, D = fit.shape
    model = build(a, D).cuda()
    nparams = sum(q.numel() for q in model.parameters())
    params = [q for q in model.parameters()]
    fwd = torch.compile(model, dynamic=False) if a.compile else model

    lr_t = torch.tensor(a.lr, device='cuda')
    opt = torch.optim.AdamW(params, lr=lr_t, betas=(a.beta1, a.beta2), eps=a.eps, weight_decay=a.wd,
                            fused=True, capturable=True)
    lrs = torch.zeros(SMAX, device='cuda')
    emaw = torch.ones(SMAX, device='cuda')
    ema = [q.detach().clone() for q in params]
    step = torch.zeros((), dtype=torch.long, device='cuda')  # index of the step being taken (0-based)
    losses = torch.zeros(SMAX, device='cuda')

    def train_step():
        idx = torch.randint(N, (a.batch,), device='cuda')
        x = fit[idx]
        t, w = sample_t(a, a.batch)
        z = torch.randn_like(x)
        xt = t[:, None]*x + (1 - t)[:, None]*z
        loss = (fwd(xt, 999*t) - (x - z)).square().mean(1).mean()
        loss.backward()
        if a.clip > 0:
            torch.nn.utils.clip_grad_norm_(params, a.clip, foreach=True)
        si = step.view(1)
        lr_t.copy_(lrs.index_select(0, si).squeeze(0))
        opt.step()
        diff = torch._foreach_sub(params, ema)
        torch._foreach_mul_(diff, emaw.index_select(0, si).squeeze(0))
        torch._foreach_add_(ema, diff)
        losses.index_copy_(0, si, loss.detach().view(1))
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
        step.zero_(); losses.zero_()
        torch.cuda.synchronize()

    # warm-up (compiles; lr table = 0 so parameters do not move), capture, reset optimizer state and EMA
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    t_c0 = time.time()
    with torch.cuda.stream(s):
        for _ in range(4):
            opt.zero_grad(set_to_none=True)
            train_step()
            step.zero_()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    opt.zero_grad(set_to_none=True)
    with torch.cuda.graph(g):
        train_step()
    torch.cuda.synchronize()
    reset()
    compile_seconds = time.time() - t_c0

    # alone-throughput: replay with lr = 0 (identical kernels), only valid when nothing else runs on the GPU
    rate, measured = a.rate, False
    if a.measure or a.rate is None:
        M = a.measure or 2000
        for _ in range(50):
            g.replay()
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(M):
            g.replay()
        torch.cuda.synchronize(); rate = M/(time.time() - t0); measured = True
        reset()
        rec = dict(name=a.name, params=nparams, batch=a.batch, steps_per_s=rate, compile_seconds=compile_seconds,
                   tf32=a.tf32, compile=a.compile, args=vars(a))
        with open(Path(__file__).resolve().parent/'throughput.jsonl', 'a') as f:
            f.write(json.dumps(rec) + '\n')
        print(json.dumps({k: v for k, v in rec.items() if k != 'args'}), flush=True)
        if a.measure:
            return
    S = a.steps if a.steps else int(a.budget*rate)
    assert S <= SMAX
    lrs[:S] = torch.as_tensor(lr_table(a, S), dtype=torch.float32, device='cuda')
    emaw[:S] = torch.as_tensor(ema_table(a, S), dtype=torch.float32, device='cuda')
    torch.cuda.synchronize()

    out = RUNS/a.name; out.mkdir(parents=True, exist_ok=True)
    print(f'{a.name}: params {nparams}, steps {S}, batch {a.batch}, compile/capture {compile_seconds:.1f}s', flush=True)
    hold = torch.as_tensor(cell['holdout'], dtype=torch.float32, device='cuda')
    vsets = []
    for j in range(5):
        gg = torch.Generator(device='cpu'); gg.manual_seed(1_000_003 + j)
        tv = common.TIME_MIN + (common.TIME_MAX - common.TIME_MIN)*torch.rand((1, len(hold)), generator=gg, dtype=torch.float64)
        zv = torch.randn((1, len(hold), D), generator=gg, dtype=torch.float64)
        vsets.append((tv.float().cuda(), zv.float().cuda()))
    vsets.append(common.eval_draws(len(hold), D, 'cuda'))
    evalm_v = build(a, D).cuda().eval()
    curve = []

    def validate(step_i):
        rec = dict(step=step_i)
        for tag, src_params in (('raw', params), ('ema', ema)):
            if tag == 'ema' and not (a.ema_decay > 0 and step_i > a.ema_start):
                continue
            with torch.no_grad():
                for q, e in zip(evalm_v.parameters(), src_params):
                    q.copy_(e)
            vals = [float(common.per_sample_loss(lambda x, c: evalm_v(x, c), hold, tv, zv).mean()) for tv, zv in vsets]
            rec[tag] = dict(V=vals[:5], K64=vals[5])
        curve.append(rec)

    torch.cuda.synchronize(); t0 = time.time()
    for i in range(S):
        g.replay()
        if (i + 1) % a.val_every == 0:
            torch.cuda.synchronize(); validate(i + 1)
        if (i + 1) % a.log_every == 0 or i + 1 == S:
            torch.cuda.synchronize()
            seg = losses[max(0, i + 1 - a.log_every):i + 1].mean().item()
            print(f'  step {i+1}/{S}  train loss (last {a.log_every}) {seg:.5f}  lr {lrs[i].item():.2e}  '
                  f'{time.time()-t0:.0f}s', flush=True)
            if not math.isfinite(seg):
                raise FloatingPointError('non-finite loss')
    torch.cuda.synchronize(); train_seconds = time.time() - t0

    # evaluation: EMA weights (or final raw weights if no EMA), uncompiled, fp32 without TF32
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    evalm = build(a, D).cuda().eval()
    final_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    with torch.no_grad():
        for q, e in zip(evalm.parameters(), ema if a.ema_decay > 0 else params):
            q.copy_(e)
    res = dict(name=a.name, args=vars(a), params=nparams, steps=S, batch=a.batch, train_seconds=train_seconds,
               alone_rate=rate, alone_rate_measured_in_process=measured,
               implied_alone_seconds=S/rate,
               compile_seconds=compile_seconds, train_steps_per_s_in_run=S/train_seconds,
               train_loss_last=float(losses[S - min(S, 2000):S].mean().item()))
    for split in ('holdout', 'test'):
        m, ls, _ = common.evaluate(lambda x, c: evalm(x, c), cell[split])
        np.savez_compressed(out/f'losses_{split}.npz', ls=ls.astype(np.float32))
        res[f'{split}_loss'] = m
        if a.ema_decay > 0:  # also record final raw weights (not the rule; diagnostic only)
            rawm = build(a, D).cuda().eval(); rawm.load_state_dict(final_state)
            res[f'{split}_loss_raw_final'] = common.evaluate(lambda x, c: rawm(x, c), cell[split])[0]
    torch.save(dict(args=vars(a), ema_state=evalm.state_dict(), final_state=final_state,
                    normalization=dict(mean=cell['mean'], scale=cell['scale'])), out/'model.pt')
    np.save(out/'train_losses.npy', losses[:S].cpu().numpy())
    json.dump(res, open(out/'result.json', 'w'), indent=1)
    json.dump(curve, open(out/'val_curve.json', 'w'))
    print(json.dumps({k: v for k, v in res.items() if k != 'args'}), flush=True)


if __name__ == '__main__':
    main()
