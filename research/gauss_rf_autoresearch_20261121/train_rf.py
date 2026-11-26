"""Packed trainer of the Gaussian rectified-flow recipe study: K two-core models (velocity + kernel score) in one
process, torch.func.vmap over stacked parameters, the whole step in one CUDA graph (as winner_pack.py).

Math per model (fixed by the brief): Y_t = t X + (1 - t) Z, Z ~ N(0, I_30) (generalized-t only in the bonus cells),
network called as v(Y_t, 999 t); loss = mean_{batch,coord} (v - (X - Z))^2 + mean_{batch,coord} (s - psi(Z))^2.
Data / partition / normalisation / initialisation: as winner_pack (T._training_data, T.seed_everything(seed) then
T._build_training_model). Draws per model: own CUDA generator seeded with the seed, per step randint(N), rand(B),
randn(B, D) (then the radius draws of the source for non-Gaussian cells) - the order of winner_pack.

Free (this study), per pack (shared): steps S, batch B, architecture (width, blocks, modulation scale, condition dim),
precision (tf32 | fp32); per member: peak LR, warm-up fraction, final LR ratio, EMA decay and start fraction, weight
decay, clip, and the training distribution of t:
  tsamp = 'u'           t = 0.001 + 0.999 u                          (uniform, as the grid)
  tsamp = 'mix:p'       with prob p uniform as above, with prob 1-p  t = 1/(1+lam), log lam ~ U[log 1e-3, log 999]
                        (one uniform u per sample: u < p -> uniform branch at u/p, else log-lam branch at (u-p)/(1-p))
Optimizer: AdamW written with foreach ops (same update as torch's fused AdamW) so that the LR can differ per model;
LR(s) = peak s/W for s <= W, then peak (r + (1-r)/2 (1 + cos(pi (s-W)/(S-W)))).
EMA per model: raw weights through E = int(start S), then ema += (1-decay)(p - ema). Downstream weights: EMA at the
last step (no checkpoint selection).

Per member it writes runs/<pack>/<member>/: model.pt (dict ema/raw state dicts of the full NativeGenTFlow, arch,
recipe), losses.npy (S, 2), result.json (selection-set score + curves file, held-out loss guard, throughput).
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.func import functional_call, stack_module_state, vmap

import common as C

C.code_path()
from models import training as T                                    # noqa: E402
from models.native_gent import kernel_score                          # noqa: E402
import evalcurves as EV                                              # noqa: E402
from safe_noise import safe_gent_noise                               # noqa: E402

TIME_MIN, TIME_MAX, CONDITION = 0.001, 1.0, 999.
LAM_LO, LAM_HI = 1e-3, 999.


class Block(nn.Module):
    """ConditionedResidualBlock with a free modulation scale (0.1 = canonical)."""
    def __init__(self, width, condition_dim, mod_scale):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.modulation = nn.Linear(condition_dim, 2*width)
        self.first = nn.Linear(width, width); self.second = nn.Linear(width, width)
        nn.init.zeros_(self.second.weight); nn.init.zeros_(self.second.bias)
        self.mod_scale = mod_scale

    def forward(self, x, condition):
        gain, bias = self.modulation(condition).chunk(2, 1)
        h = self.norm(x)*(1+self.mod_scale*gain)+self.mod_scale*bias
        h = self.second(torch.nn.functional.silu(self.first(torch.nn.functional.silu(h))))
        return x+h


class Core(nn.Module):
    """PointResidualCore with free width / blocks / condition dim / modulation scale (same layer order)."""
    def __init__(self, dimension, width=512, blocks=4, condition_dim=128, mod_scale=.1, skip=0, final_act=1):
        super().__init__()
        self.register_buffer('condition_frequencies', torch.exp(
            -math.log(10000)*torch.arange(condition_dim//2)/(condition_dim//2-1)))
        self.condition = nn.Sequential(nn.Linear(condition_dim, condition_dim), nn.SiLU(),
                                       nn.Linear(condition_dim, condition_dim))
        self.input = nn.Linear(dimension, width)
        self.blocks = nn.ModuleList(Block(width, condition_dim, mod_scale) for _ in range(blocks))
        self.output = nn.Linear(width, dimension)
        nn.init.zeros_(self.output.weight); nn.init.zeros_(self.output.bias)
        self.final_act = bool(final_act)
        self.skip = bool(skip)
        if self.skip:
            # learned time-dependent diagonal linear path a(t) * x (zero at init; NOT an analytic c_skip)
            self.skip_gain = nn.Linear(condition_dim, dimension)
            nn.init.zeros_(self.skip_gain.weight); nn.init.zeros_(self.skip_gain.bias)

    def forward(self, x, condition):
        time = condition[:, None]*self.condition_frequencies
        embedded = self.condition(torch.cat((time.sin(), time.cos()), 1))
        h = self.input(x)
        for block in self.blocks:
            h = block(h, embedded)
        out = self.output(torch.nn.functional.silu(h) if self.final_act else h)
        if self.skip:
            out = out+self.skip_gain(embedded)*x
        return out


CANON = dict(width=512, blocks=4, condition_dim=128, mod_scale=.1, skip=0, final_act=1)


def lr_curve(S, peak, warm_frac, final_ratio):
    s = np.arange(1, S+1, dtype=np.float64)
    W = int(warm_frac*S)
    prog = np.clip((s-W)/max(S-W, 1), 0, 1)
    m = final_ratio+(1-final_ratio)*0.5*(1+np.cos(np.pi*prog))
    if W:
        m = np.where(s <= W, m*s/W, m)
    return peak*m


def ema_curve(S, decay, start_frac):
    s = np.arange(1, S+1)
    return np.where(s > int(start_frac*S), 1-decay, 1.0)


def parse_tsamp(text):
    if text == 'u':
        return 1.0
    kind, p = text.split(':')
    assert kind == 'mix'
    return float(p)


DEFAULT_MEMBER = dict(lr=3e-4, warm=0.02, final=0.01, ema=0.9998, ema_start=0.75, wd=1e-6, clip=1.0, tsamp='u')


def build_members(spec):
    out = []
    for m in spec['members']:
        mm = dict(DEFAULT_MEMBER); mm.update(m)
        mm['cell'] = C.KEY[mm['task']]
        mm['name'] = mm.get('name') or f"{mm['variant']}__{mm['task']}__s{mm['seed']}"
        out.append(mm)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--spec', type=Path, required=True, help='pack JSON: name, steps, batch, arch, precision, members')
    p.add_argument('--measure', type=int, default=0, help='only time N graph replays (no training)')
    p.add_argument('--no-eval', action='store_true')
    p.add_argument('--log-every', type=int, default=5000)
    p.add_argument('--stop', type=int, default=0, help='check only: stop after N steps, save losses, no outputs')
    a = p.parse_args()
    spec = json.loads(a.spec.read_text())
    S, B = int(spec['steps']), int(spec['batch'])
    arch = dict(CANON); arch.update(spec.get('arch', {}))
    canonical_arch = arch == CANON
    precision = spec.get('precision', 'tf32')
    beta, nu = spec.get('beta', '2'), spec.get('nu', 'inf')
    fb, fn = float(beta), float(nu)
    members = build_members(spec)
    K = len(members)
    out_root = C.HERE/'runs'/spec['name']
    out_root.mkdir(parents=True, exist_ok=True)
    dev = torch.device('cuda')

    # ---- data (one copy per task), models (canonical init per seed)
    torch.set_num_threads(2)            # as fair_campaign.run: the CPU reduction order of the normalisation
    tasks = {}
    for m in members:
        if m['cell'] not in tasks:
            tasks[m['cell']] = C.load_task(m['cell'], beta=beta, nu=nu)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    data, models = {}, []
    for m in members:
        tk = tasks[m['cell']]
        cfg = dataclasses.replace(tk['config'], seed=int(m['seed']))
        if m['cell'] not in data:
            data[m['cell']] = T._training_data(tk['fit'], tk['holdout'], cfg)
        d = data[m['cell']]
        T.seed_everything(int(m['seed']))
        model = T._build_training_model('rectified_flow', cfg, d[0], d[3], d[4], dev, None)
        if not canonical_arch:
            torch.manual_seed(int(m['seed']))
            model.core = Core(30, **arch).to(dev)
            model.score_core = copy.deepcopy(model.core)
        models.append(model)
    for cell, d in data.items():                         # protocol normalisation = the grid's
        res = EV.base_result(cell)
        assert torch.equal(d[3].reshape(-1).cpu().float(), torch.as_tensor(np.asarray(res.normalization_mean)).reshape(-1).cpu().float()), cell
        assert float(d[4]) == float(res.normalization_scale), cell
    nparams = sum(q.numel() for q in models[0].parameters())

    order = list(data)
    sizes = [data[m['cell']][0].shape[0] for m in members]
    starts = np.cumsum([0]+[data[c][0].shape[0] for c in order])
    flat = torch.cat([data[c][0] for c in order]).to(dev)
    offsets = torch.tensor([int(starts[order.index(m['cell'])]) for m in members], device=dev)[:, None]
    D = flat.shape[1]

    pv, bv = stack_module_state([mo.core for mo in models])
    ps, _ = stack_module_state([mo.score_core for mo in models])
    buffers = {n: b[0] for n, b in bv.items()}
    keys = list(pv)
    leaves = [pv[n] for n in keys]+[ps[n] for n in keys]
    Lv = len(keys)
    template = copy.deepcopy(models[0].core).to('meta')

    def one(pp, bb, x, c):
        return functional_call(template, (pp, bb), (x, c))
    batched = vmap(one, in_dims=(0, None, 0, 0))

    def pack_loss(pv_, ps_, bb, xt, cond, vt, st):
        lv = (batched(pv_, bb, xt, cond)-vt).square().mean((1, 2))
        ls = (batched(ps_, bb, xt, cond)-st).square().mean((1, 2))
        return lv, ls
    loss_fn = torch.compile(pack_loss, dynamic=False)

    gens = []
    for m in members:
        g = torch.Generator(device=dev); g.manual_seed(int(m['seed'])); gens.append(g)
    steps_buf = S if not a.measure else a.measure+64
    lr_tab = torch.zeros(steps_buf, K, device=dev)
    ema_tab = torch.ones(steps_buf, K, device=dev)
    wd = torch.tensor([m['wd'] for m in members], device=dev)
    clip = torch.tensor([m['clip'] for m in members], device=dev)
    pmix = torch.tensor([parse_tsamp(m['tsamp']) for m in members], device=dev)[:, None]
    lr_now = torch.zeros(K, device=dev)
    ema_now = torch.ones(K, device=dev)
    b1, b2, eps = 0.9, 0.999, 1e-8
    mom = [torch.zeros_like(q) for q in leaves]
    vel = [torch.zeros_like(q) for q in leaves]
    ema = [q.detach().clone() for q in leaves]
    step = torch.zeros((), dtype=torch.long, device=dev)
    stepf = torch.zeros((), device=dev)
    losses = torch.zeros(steps_buf, K, 2, device=dev)
    for q in leaves:
        q.requires_grad_(True)

    def view(vec, q):
        return vec.view(K, *([1]*(q.dim()-1)))

    lo, hi = TIME_MIN, TIME_MAX
    llo, lhi = math.log(LAM_LO), math.log(LAM_HI)
    gaussian = beta == '2' and nu == 'inf'

    def train_step():
        idx = torch.stack([torch.randint(n, (B,), device=dev, generator=g) for n, g in zip(sizes, gens)])
        u = torch.stack([torch.rand(B, device=dev, generator=g) for g in gens])
        z = torch.stack([torch.randn(B, D, device=dev, generator=g) for g in gens])
        if gaussian:
            noise = z
        else:
            noise = torch.stack([safe_gent_noise(z[k], fb, fn, g) for k, g in enumerate(gens)])
        st = torch.stack([kernel_score(noise[k], fb, fn) for k in range(K)]) if not gaussian else noise
        x = flat[idx+offsets]
        tu = lo+(hi-lo)*(u/pmix).clamp(max=1.0)
        w = ((u-pmix)/(1-pmix).clamp(min=1e-12)).clamp(0.0, 1.0)
        tl = 1/(1+torch.exp(llo+(lhi-llo)*w))
        t = torch.where(u < pmix, tu, tl)
        xt = t[..., None]*x+(1-t)[..., None]*noise
        cond = CONDITION*t
        lv, ls = loss_fn(pv, ps, buffers, xt, cond, x-noise, st)
        (lv.sum()+ls.sum()).backward()
        with torch.no_grad():
            grads = [q.grad for q in leaves]
            nrm = torch._foreach_norm([g_[k] for k in range(K) for g_ in grads])
            sq = torch.stack(nrm).view(K, 2*Lv).square().sum(1)
            coef = (clip/(sq.sqrt()+1e-6)).clamp(max=1.0)
            torch._foreach_mul_(grads, [view(coef, g_) for g_ in grads])
            si = step.view(1)
            lr_now.copy_(lr_tab.index_select(0, si).squeeze(0))
            ema_now.copy_(ema_tab.index_select(0, si).squeeze(0))
            stepf.add_(1)
            # AdamW (torch semantics): p *= 1 - lr wd; m = lerp(m, g, 1-b1); v = b2 v + (1-b2) g^2;
            # p -= lr/bc1 * m / (sqrt(v)/sqrt(bc2) + eps)
            torch._foreach_mul_(leaves, [view(1-lr_now*wd, q) for q in leaves])
            torch._foreach_lerp_(mom, grads, 1-b1)
            torch._foreach_mul_(vel, b2)
            torch._foreach_addcmul_(vel, grads, grads, 1-b2)
            bc1 = 1-torch.pow(b1, stepf); bc2s = torch.sqrt(1-torch.pow(b2, stepf))
            den = torch._foreach_sqrt(vel)
            torch._foreach_div_(den, [bc2s]*len(den))
            torch._foreach_add_(den, eps)
            upd = torch._foreach_div(mom, den)
            torch._foreach_mul_(upd, [view(-lr_now/bc1, q) for q in leaves])
            torch._foreach_add_(leaves, upd)
            diff = torch._foreach_sub(leaves, ema)
            torch._foreach_mul_(diff, [view(ema_now, q) for q in leaves])
            torch._foreach_add_(ema, diff)
            losses.index_copy_(0, si, torch.stack([lv.detach(), ls.detach()], 1).view(1, K, 2))
            step.add_(1)

    init = [q.detach().clone() for q in leaves]

    def reset():
        with torch.no_grad():
            for q, q0, e, m_, v_ in zip(leaves, init, ema, mom, vel):
                q.copy_(q0); e.copy_(q0); m_.zero_(); v_.zero_()
            step.zero_(); stepf.zero_(); losses.zero_()
        torch.cuda.synchronize()

    tf32 = precision == 'tf32'
    torch.backends.cuda.matmul.allow_tf32 = tf32; torch.backends.cudnn.allow_tf32 = tf32
    t_c0 = time.time()
    s_ = torch.cuda.Stream(); s_.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_):
        for _ in range(4):
            for q in leaves:
                q.grad = None
            train_step()
            step.zero_()
    torch.cuda.current_stream().wait_stream(s_)
    graph = torch.cuda.CUDAGraph()
    for g in gens:
        graph.register_generator_state(g)
    for q in leaves:
        q.grad = None
    with torch.cuda.graph(graph):
        train_step()
    torch.cuda.synchronize()
    reset()
    compile_seconds = time.time()-t_c0
    cores = 2*K

    if a.measure:
        for _ in range(30):
            graph.replay()
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(a.measure):
            graph.replay()
        torch.cuda.synchronize(); el = time.time()-t0
        res = dict(name=spec['name'], K=K, batch=B, arch=arch, precision=precision, steps_per_s=a.measure/el,
                   core_samples_per_s=a.measure*cores*B/el, gpu_seconds_per_model_70k=70000/(a.measure/el)/K,
                   peak_alloc_gib=torch.cuda.max_memory_allocated()/2**30, params_per_model=nparams,
                   compile_seconds=compile_seconds, time=time.strftime('%H:%M:%S', time.gmtime()))
        print(json.dumps(res), flush=True)
        with open(C.HERE/'results/throughput.jsonl', 'a') as f:
            f.write(json.dumps(res)+'\n')
        return

    lr_tab.copy_(torch.as_tensor(np.stack([lr_curve(S, m['lr'], m['warm'], m['final']) for m in members], 1),
                                 dtype=torch.float32))
    ema_tab.copy_(torch.as_tensor(np.stack([ema_curve(S, m['ema'], m['ema_start']) for m in members], 1),
                                  dtype=torch.float32))
    torch.cuda.synchronize()
    print(f"pack {spec['name']}: K={K}, params/model {nparams}, S={S}, B={B}, arch {arch}, {precision}, "
          f"compile+capture {compile_seconds:.1f}s, peak {torch.cuda.max_memory_allocated()/2**30:.2f} GiB", flush=True)
    t0 = time.time()
    for i in range(S):
        graph.replay()
        N = i+1
        if N % a.log_every == 0 or N == S:
            seg = losses[max(0, N-a.log_every):N].mean(0).cpu().numpy()
            el = time.time()-t0
            print(f'  step {N}/{S}  vel {seg[:, 0].min():.4f}/{seg[:, 0].mean():.4f}/{seg[:, 0].max():.4f}  '
                  f'score {seg[:, 1].mean():.4f}  {el:.0f}s  {N/el:.2f} steps/s', flush=True)
            if not np.isfinite(seg).all():
                print('  NON-FINITE losses in', [members[k]['name'] for k in range(K) if not np.isfinite(seg[k]).all()],
                      flush=True)
        if a.stop and N == a.stop:
            np.save(out_root/'stop_losses.npy', losses[:N].cpu().numpy())
            print('stopped at', N, flush=True)
            return
    torch.cuda.synchronize()
    train_seconds = time.time()-t0
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    L = losses.cpu().numpy()
    ema_v = dict(zip(keys, ema[:Lv])); ema_s = dict(zip(keys, ema[Lv:]))
    raw_v = dict(zip(keys, leaves[:Lv])); raw_s = dict(zip(keys, leaves[Lv:]))
    summary = []
    for k, m in enumerate(members):
        mdir = out_root/m['name']; mdir.mkdir(parents=True, exist_ok=True)
        model = models[k]
        def put(sv, ss):
            with torch.no_grad():
                for n_ in keys:
                    model.core.get_parameter(n_).copy_(sv[n_][k])
                    model.score_core.get_parameter(n_).copy_(ss[n_][k])
            return {n_: v.detach().cpu().clone() for n_, v in model.state_dict().items()}
        raw_state = put(raw_v, raw_s)
        ema_state = put(ema_v, ema_s)              # model now holds the EMA weights
        model.eval()
        tot = L[:, k, 0]+L[:, k, 1]
        w = 2000
        cs = np.convolve(tot, np.ones(w)/w, mode='valid')
        spike = float(cs[int(0.05*len(cs)):].max()/np.median(cs[int(0.05*len(cs)):])) if len(cs) > 20 else None
        recipe = dict(spec={kk: v for kk, v in spec.items() if kk != 'members'}, member=m, arch=arch,
                      precision=precision, steps=S, batch=B)
        torch.save(dict(ema=ema_state, raw=raw_state, recipe=recipe, arch=arch, canonical_arch=canonical_arch),
                   mdir/'model.pt')
        np.save(mdir/'losses.npy', L[:, k].astype(np.float32))
        row = dict(name=m['name'], variant=m['variant'], task=m['task'], seed=int(m['seed']), recipe=recipe,
                   params=nparams, K=K, train_seconds=train_seconds, steps_per_s=S/train_seconds,
                   gpu_seconds_per_model_packed=train_seconds/K, compile_seconds=compile_seconds,
                   finite=bool(np.isfinite(tot).all()), spike_ratio=spike,
                   train_loss_last2k=[float(L[-2000:, k, 0].mean()), float(L[-2000:, k, 1].mean())])
        if not a.no_eval and row['finite']:
            t1 = time.time()
            F, Tr = EV.selection_curves(m['cell'], model)
            row['sel'] = EV.selection_score(m['cell'], F, Tr)
            lv, ls = EV.heldout_losses(model, EV.holdout_normalized(m['cell']), fb, fn)
            row.update(heldout_velocity=float(lv.mean()), heldout_score=float(ls.mean()), eval_seconds=time.time()-t1)
            np.savez_compressed(mdir/'selection.npz', F=F.astype(np.float32), T=Tr.astype(np.float32), lv=lv, ls=ls)
        C.write_json(mdir/'result.json', row)
        summary.append(row)
        print(json.dumps({kk: row.get(kk) for kk in ('name', 'sel', 'heldout_velocity', 'heldout_score', 'spike_ratio')}),
              flush=True)
    C.write_json(out_root/'pack.json', dict(spec=spec, train_seconds=train_seconds, compile_seconds=compile_seconds,
                                             steps_per_s=S/train_seconds, K=K, finished=time.strftime('%F %T', time.gmtime())))


if __name__ == '__main__':
    main()
