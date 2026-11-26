"""The spiral "winner" training recipe applied to K two-head generalized-t rectified-flow models in ONE process.

Model: models.native_gent.NativeGenTFlow (frozen worktree, imported read-only): a velocity core and a kernel-score
core (two copies of the unchanged PointResidualCore(30, 512)), built by the canonical builder right after
seed_everything(seed). The ball (beta = nu = inf) has no kernel score: its score core is never trained and stays at
its initial weights (a copy of the velocity core's initialisation), and it costs one core per step.

Per model the math is (winner recipe, paper/notes/spiral_autoresearch_20261120/train.py with
--arch canonical --tf32 --compile --batch 4096 --lr 3e-4 --schedule cosine --warmup 0.02 --final-lr-ratio 0.01
--ema-decay 0.9998 --ema-start 0.75 --wd 1e-6 --clip 1.0):
  * draws: the model's own CUDA generator, seeded with its seed, per step in the order randint(N) (fit row),
    rand(B) (t), randn(B, D) (Gaussian), then the radius draws of models.native_gent.gent_noise (none for the
    Gaussian cell, which uses the normal draw itself); t = 0.001 + 0.999 u, condition 999 t;
    Z = gent_noise(...), Y_t = t X + (1 - t) Z;
  * loss = mean_{batch, coord} (v(Y_t, 999 t) - (X - Z))^2 + mean_{batch, coord} (s(Y_t, 999 t) - psi(Z))^2 with
    psi = models.native_gent.kernel_score on the same draw (the form of NativeGenTFlow.two_head_loss); velocity
    term only for the ball;
  * gradient clipping per model: clip_grad_norm_ semantics (max norm 1.0) over ALL parameters of that model
    (both cores), independently of the other models;
  * fused capturable AdamW (betas 0.9/0.999, eps 1e-8, weight decay 1e-6) over the stacked (K, ...) parameters
    (elementwise, so equal to K separate optimizers); LR(s) = peak * s/W for s <= W, then
    peak * (r + (1 - r)/2 (1 + cos(pi (s - W)/(S - W)))), W = int(0.02 S), r = 0.01, peak 3e-4;
  * EMA of both cores per model: ema = raw weights through step E = int(0.75 S), then ema += (1 - 0.9998)(p - ema);
  * the weights used downstream = the EMA weights at the last step (no checkpoint selection);
  * TF32 matmuls in training; the whole step (draws, forward, backward, clip, AdamW, LR lookup, EMA, loss record)
    is one CUDA graph, forward + loss compiled with torch.compile (vmap inside).
With a Gaussian cell the velocity core sees exactly the draws of winner_recipe/packed_train.py (same seed, same
warm-up/capture sequence); it differs from that single-head run through the shared clip (the score gradients enter
the per-model norm) and through float rounding of different fused kernels.

Every ckpt_every steps and at the last step, for every model:
  * <train_dir>/checkpoints/step{N:07d}.pt: dict(step, raw=state_dict, ema=state_dict or None (EMA not started),
    ...), fp32 state dicts of the full NativeGenTFlow (keys core.*, score_core.*);
  * Jacobian-trace log: Response(lambda) = exact tr dq/dy (models.neural_fields.exact_divergence of
    models.native_tasks.PosteriorReadout, i.e. q = NativeGenTFlow.canonical_posterior, the protocol's Response) at
    the first 256 test points of the task (protocol test order) and the 29 protocol lambdas, FP32 without TF32, for
    the raw weights and (after E) the EMA weights; Gaussian cells also get |Response - exact Response| (MAE over the
    256 points) and the signed mean error per lambda against seed_pilot/exact_reference.npz; plus the velocity
    head's holdout FM loss on the 64 fixed draws per point of spiral_autoresearch_20261120/common.evaluate
    (copied here: EVAL_SEED 20261120, CPU generator, t then z). Written to <train_dir>/trace.jsonl and
    <train_dir>/trace/step{N:07d}.npz.
At the end: the canonical fixed-step checkpoint (models.training._save_fixed_step_checkpoint) with model_state =
EMA at the last step, final_model_state = raw weights at the last step, and a single history row at step S whose
validation_loss is the canonical native two-head holdout loss (models.training._validation_loss) of those EMA
weights; the loader's best-step rule is then satisfied by the only validated candidate. Also <train_dir>/
train_losses.npy (S, 2): per-step velocity and score loss (NaN score for the ball) and <train_dir>/train.json.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Callable

import numpy as np
import torch
from torch.func import functional_call, stack_module_state, vmap

from models import training as T
from models.native_gent import gent_noise, kernel_parameters, kernel_score, is_ball, is_gaussian
from safe_noise import safe_gent_noise   # 2026-11-21: safe Gamma(shape < 1), see safe_noise.py
from models.native_tasks import PosteriorReadout
from models.neural_fields import exact_divergence

EXECUTION = 'winner_pack_v1'
BATCH, PEAK_LR, WEIGHT_DECAY, CLIP = 4096, 3e-4, 1e-6, 1.0
BETAS, EPS = (0.9, 0.999), 1e-8
WARMUP_FRACTION, FINAL_LR_RATIO = 0.02, 0.01
EMA_DECAY, EMA_START_FRACTION = 0.9998, 0.75
TIME_MIN, TIME_MAX, CONDITION = 0.001, 1.0, 999.
EVAL_SEED, EVAL_DRAWS = 20261120, 64           # spiral_autoresearch_20261120/common.py
CKPT_EVERY = 20000
TRACE_POINTS = 256


def trainer_sha256():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def config_fields(steps):
    """TrainingConfig fields that state the recipe (the receipt's actual_config)."""
    warm = int(WARMUP_FRACTION*steps)
    return dict(steps=steps, batch_size=BATCH, learning_rate=PEAK_LR, weight_decay=WEIGHT_DECAY,
                gradient_clip_norm=CLIP, warmup_steps=warm, terminal_decay_steps=steps-warm,
                terminal_learning_rate_ratio=FINAL_LR_RATIO, ema_decay=EMA_DECAY,
                ema_start_step=int(EMA_START_FRACTION*steps), validation_interval_steps=steps,
                optimizer_schedule_policy='native_v1', deterministic=False, training_execution='vmap_pack_v1')


def recipe(steps, ckpt_every=CKPT_EVERY):
    """Everything about the training that TrainingConfig cannot state; part of the stage fingerprint."""
    warm = int(WARMUP_FRACTION*steps)
    return dict(
        execution=EXECUTION, steps=steps, batch_size_per_model=BATCH,
        optimizer=dict(name='AdamW', fused=True, capturable=True, betas=list(BETAS), eps=EPS,
                       weight_decay=WEIGHT_DECAY),
        learning_rate=dict(peak=PEAK_LR, warmup_steps=warm, final_ratio=FINAL_LR_RATIO,
                           formula='peak*s/W for s<=W, else peak*(r+(1-r)/2*(1+cos(pi*(s-W)/(S-W)))), s=1..S'),
        ema=dict(decay=EMA_DECAY, start_step=int(EMA_START_FRACTION*steps),
                 rule='ema = raw weights through start_step, then ema += (1-decay)*(p-ema) after each step'),
        weights='ema_final (EMA at the last step; no checkpoint selection; one validation, at step S)',
        gradient_clip=dict(max_norm=CLIP, scope='per model, all parameters of both cores'),
        loss='mean (v - (X - Z))^2 + mean (s - psi(Z))^2 on one shared draw; velocity only for the ball',
        time_sampling=f'U[{TIME_MIN}, {TIME_MAX}], condition 999 t',
        draws='own CUDA generator per model seeded with its seed: randint(N), rand(B), randn(B, D), then '
              'gent_noise radius draws; 4 eager warm-up steps and the graph capture precede step 1',
        precision='fp32 parameters, TF32 matmuls in training; evaluations fp32 without TF32',
        execution_detail='torch.func.vmap over stacked parameters, torch.compile(forward+loss), whole step in '
                         'one CUDA graph',
        ball_score_core='not trained (initial weights)', checkpoint_every=ckpt_every,
        trace=dict(points=TRACE_POINTS, readout='response (exact trace)', lambdas='29 protocol lambdas'))


def lr_table(steps):
    s = np.arange(1, steps+1, dtype=np.float64)
    warm = int(WARMUP_FRACTION*steps)
    prog = np.clip((s-warm)/max(steps-warm, 1), 0, 1)
    m = FINAL_LR_RATIO+(1-FINAL_LR_RATIO)*0.5*(1+np.cos(np.pi*prog))
    if warm:
        m = np.where(s <= warm, m*s/warm, m)
    return PEAK_LR*m


def ema_table(steps):
    start = int(EMA_START_FRACTION*steps)
    s = np.arange(1, steps+1)
    return np.where(s > start, 1-EMA_DECAY, 1.0)


def holdout_draws(n, d, device):
    """common.eval_draws: t (64, n), z (64, n, d), float32, one CPU generator seeded EVAL_SEED."""
    g = torch.Generator(device='cpu'); g.manual_seed(EVAL_SEED)
    t = TIME_MIN+(TIME_MAX-TIME_MIN)*torch.rand((EVAL_DRAWS, n), generator=g, dtype=torch.float64)
    z = torch.randn((EVAL_DRAWS, n, d), generator=g, dtype=torch.float64)
    return t.float().to(device), z.float().to(device)


@torch.no_grad()
def holdout_fm_loss(core, x, t, z, chunk=16):
    """common.per_sample_loss + mean: velocity FM loss on the fixed draws, fp32 without TF32."""
    out = []
    for a in range(0, t.shape[0], chunk):
        tt, zz = t[a:a+chunk], z[a:a+chunk]
        kk, n, d = zz.shape
        xt = tt[..., None]*x[None]+(1-tt[..., None])*zz
        v = core(xt.reshape(kk*n, d), (CONDITION*tt).reshape(kk*n))
        out.append((v.reshape(kk, n, d)-(x[None]-zz)).square().mean(-1))
    return float(torch.cat(out).double().mean())


def response_curve(model, x, lam, chunk=3712):
    """Exact Response (n, L) of the velocity head: the protocol's exact_divergence of PosteriorReadout."""
    n, L = len(x), len(lam)
    rows = x.repeat(L, 1)
    scales = torch.as_tensor(np.asarray(lam), dtype=x.dtype, device=x.device).repeat_interleave(n)
    adapter = PosteriorReadout(model)
    out = [exact_divergence(adapter, rows[a:a+chunk], scales[a:a+chunk]).detach()
           for a in range(0, n*L, chunk)]
    return torch.cat(out).view(L, n).T.double().cpu().numpy()


@dataclass
class Member:
    family: str
    fit: Any
    holdout: Any
    config: T.TrainingConfig
    checkpoint_path: Path
    log_callback: Callable | None
    name: str                      # job id
    cell: str
    train_dir: Path
    trace: dict | None = None      # dict(x=(256, D) raw test rows, lam=(29,), ref=(256, 29) exact Response or None)
    extra: dict = field(default_factory=dict)


SHARED = ('steps', 'batch_size', 'learning_rate', 'weight_decay', 'gradient_clip_norm', 'warmup_steps',
          'terminal_decay_steps', 'terminal_learning_rate_ratio', 'ema_decay', 'ema_start_step', 'time_min',
          'time_max', 'field_backbone', 'field_residual_width', 'native_variant', 'device')


def _state(names, k, stacked, j, stacked_s, own):
    """Full NativeGenTFlow state dict of model k (CPU fp32 clones), keys in the model's order."""
    out = {}
    for n in names:
        core, _, key = n.partition('.')
        if core == 'core' and key in stacked:
            out[n] = stacked[key][k]
        elif core == 'score_core' and j is not None and key in stacked_s:
            out[n] = stacked_s[key][j]
        else:
            out[n] = own[n]
    return {n: v.detach().to('cpu', torch.float32).clone().contiguous() for n, v in out.items()}


def train_pack(members, *, ckpt_every=CKPT_EVERY, log_every=2000, measure=0, compile=True,
               status: Callable | None = None, print_fn=print):
    if not members:
        raise ValueError('empty pack')
    K = len(members)
    fams = [T._canonical_family(m.family) for m in members]
    cfgs = [T._coerce_config(m.config) for m in members]
    for f, c in zip(fams, cfgs):
        if (f != 'rectified_flow' or c.native_variant != 'gent_flowmatching' or c.field_backbone != 'point_residual_v1'
                or c.training_mode != 'fixed_steps_v1' or c.training_execution != 'vmap_pack_v1'
                or c.image_shape is not None):
            raise ValueError('the winner pack trains native point gent_flowmatching models only')
        want = config_fields(c.steps)
        bad = {k: (getattr(c, k), v) for k, v in want.items() if getattr(c, k) != v}
        if bad or (c.time_min, c.time_max) != (TIME_MIN, TIME_MAX):
            raise ValueError(f'config does not state the winner recipe: {bad}')
    for name in SHARED:
        if len({repr(getattr(c, name)) for c in cfgs}) != 1:
            raise ValueError(f'pack members disagree on {name}')
    S, B = cfgs[0].steps, cfgs[0].batch_size
    E = cfgs[0].ema_start_step
    dev = T._resolve_device(cfgs[0].device)
    shapes = [kernel_parameters(c) for c in cfgs]
    has_score = [not is_ball(b, n) for b, n in shapes]
    sidx = [k for k in range(K) if has_score[k]]
    Ks = len(sidx)
    jof = {k: j for j, k in enumerate(sidx)}

    data = [T._training_data(m.fit, m.holdout, c) for m, c in zip(members, cfgs)]
    D = data[0][0].shape[1]
    if any(d[0].shape[1] != D for d in data):
        raise ValueError('pack members must share the ambient dimension')
    # one copy of the fit rows per distinct task
    keyed = {}
    for k, d in enumerate(data):
        ident = d[2]['train_sha256']
        keyed.setdefault(ident, []).append(k)
    order = list(keyed)
    first = {ident: keyed[ident][0] for ident in order}
    starts = np.cumsum([0]+[data[first[i]][0].shape[0] for i in order])
    flat = torch.cat([data[first[i]][0] for i in order]).to(dev)
    sizes = [d[0].shape[0] for d in data]
    offsets = torch.tensor([int(starts[order.index(d[2]['train_sha256'])]) for d in data], device=dev)[:, None]

    prev_tf32 = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    models = []
    for f, c, d in zip(fams, cfgs, data):
        T.seed_everything(c.seed)                          # canonical initialisation per model
        models.append(T._build_training_model(f, c, d[0], d[3], d[4], dev, None))
    if not all(hasattr(m, 'score_core') for m in models):
        raise ValueError('expected NativeGenTFlow models')
    names = list(models[0].state_dict())
    validation = [d[1].to(dev) for d in data]
    initial = [T._validation_loss(f, m, v, c, seed=c.seed+1_000_003) for f, m, v, c in zip(fams, models, validation, cfgs)]
    if not all(math.isfinite(v) for v in initial):
        raise FloatingPointError('non-finite initial validation loss')

    params_v, buffers_v = stack_module_state([m.core for m in models])
    params_s, _ = stack_module_state([models[k].score_core for k in sidx]) if Ks else ({}, {})
    buffers = {n: b[0] for n, b in buffers_v.items()}
    assert all(torch.equal(b, b[:1].expand_as(b)) for b in buffers_v.values()), 'buffers differ across models'
    keys = list(params_v)
    leaves_v = [params_v[n] for n in keys]
    leaves_s = [params_s[n] for n in keys] if Ks else []
    leaves = leaves_v+leaves_s
    template = copy.deepcopy(models[0].core).to('meta')
    nparams = sum(p.numel() for p in models[0].parameters())

    def one(pp, bb, x, c):
        return functional_call(template, (pp, bb), (x, c))

    batched = vmap(one, in_dims=(0, None, 0, 0))

    def pack_loss(pv, ps, bb, xt, cond, vt, xs, cs, st):
        lv = (batched(pv, bb, xt, cond)-vt).square().mean((1, 2))
        ls = (batched(ps, bb, xs, cs)-st).square().mean((1, 2)) if Ks else None
        return lv, ls

    loss_fn = torch.compile(pack_loss, dynamic=False) if compile else pack_loss
    gens = []
    for c in cfgs:
        g = torch.Generator(device=dev); g.manual_seed(c.seed); gens.append(g)
    sidx_t = torch.tensor(sidx, device=dev, dtype=torch.long)
    all_score = Ks == K
    any_gent = any(not is_gaussian(b, n) for b, n in shapes)

    steps_buf = S if not measure else measure+64
    lr_t = torch.tensor(0.0, device=dev)
    opt = torch.optim.AdamW(leaves, lr=lr_t, betas=BETAS, eps=EPS, weight_decay=WEIGHT_DECAY, fused=True,
                            capturable=True)
    lrs = torch.zeros(steps_buf, device=dev)
    emaw = torch.ones(steps_buf, device=dev)
    ema = [q.detach().clone() for q in leaves]
    step = torch.zeros((), dtype=torch.long, device=dev)
    losses_v = torch.zeros(steps_buf, K, device=dev)
    losses_s = torch.zeros(steps_buf, max(Ks, 1), device=dev)
    lo, hi = TIME_MIN, TIME_MAX
    Lv = len(leaves_v)

    def train_step():
        idx = torch.stack([torch.randint(n, (B,), device=dev, generator=g) for n, g in zip(sizes, gens)])
        u = torch.stack([torch.rand(B, device=dev, generator=g) for g in gens])
        z = torch.stack([torch.randn(B, D, device=dev, generator=g) for g in gens])
        noises, scores = [], []
        for k, ((beta, nu), g) in enumerate(zip(shapes, gens)):
            nk = safe_gent_noise(z[k], beta, nu, g)
            noises.append(nk)
            if has_score[k]:
                scores.append(kernel_score(nk, beta, nu))
        noise = torch.stack(noises) if any_gent else z
        x = flat[idx+offsets]
        t = lo+(hi-lo)*u
        xt = t[..., None]*x+(1-t)[..., None]*noise
        cond = CONDITION*t
        if Ks:
            st = torch.stack(scores)
            xs, cs = (xt, cond) if all_score else (xt.index_select(0, sidx_t), cond.index_select(0, sidx_t))
        else:
            st = xs = cs = None
        lv, ls = loss_fn(params_v, params_s, buffers, xt, cond, x-noise, xs, cs, st)
        (lv.sum()+ls.sum() if Ks else lv.sum()).backward()
        # per-model clip over both cores (clip_grad_norm_ semantics per model)
        gv = [q.grad for q in leaves_v]
        nv = torch._foreach_norm([g_[k] for k in range(K) for g_ in gv])
        sq = torch.stack(nv).view(K, Lv).square().sum(1)
        if Ks:
            gs = [q.grad for q in leaves_s]
            ns = torch._foreach_norm([g_[j] for j in range(Ks) for g_ in gs])
            sq = sq.index_add(0, sidx_t, torch.stack(ns).view(Ks, Lv).square().sum(1))
        coef = (CLIP/(sq.sqrt()+1e-6)).clamp(max=1.0)
        torch._foreach_mul_(gv, [coef.view(K, *([1]*(g_.dim()-1))) for g_ in gv])
        if Ks:
            cs_ = coef.index_select(0, sidx_t)
            torch._foreach_mul_(gs, [cs_.view(Ks, *([1]*(g_.dim()-1))) for g_ in gs])
        si = step.view(1)
        lr_t.copy_(lrs.index_select(0, si).squeeze(0))
        opt.step()
        diff = torch._foreach_sub(leaves, ema)
        torch._foreach_mul_(diff, emaw.index_select(0, si).squeeze(0))
        torch._foreach_add_(ema, diff)
        losses_v.index_copy_(0, si, lv.detach().view(1, K))
        if Ks:
            losses_s.index_copy_(0, si, ls.detach().view(1, Ks))
        step.add_(1)

    init = [q.detach().clone() for q in leaves]

    def reset():
        with torch.no_grad():
            for q, q0, e in zip(leaves, init, ema):
                q.copy_(q0); e.copy_(q0)
            for st_ in opt.state.values():
                for v in st_.values():
                    if torch.is_tensor(v):
                        v.zero_()
        step.zero_(); losses_v.zero_(); losses_s.zero_()
        torch.cuda.synchronize()

    # warm-up (compiles; LR table = 0 so parameters stay), capture, reset optimizer state and EMA (as packed_train.py)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    torch.cuda.reset_peak_memory_stats()
    t_c0 = time.time()
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(4):
            opt.zero_grad(set_to_none=True)
            train_step()
            step.zero_()
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    for g in gens:
        graph.register_generator_state(g)
    opt.zero_grad(set_to_none=True)
    with torch.cuda.graph(graph):
        train_step()
    torch.cuda.synchronize()
    reset()
    compile_seconds = time.time()-t_c0

    if measure:
        for _ in range(50):
            graph.replay()
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(measure):
            graph.replay()
        torch.cuda.synchronize(); el = time.time()-t0
        free, total = torch.cuda.mem_get_info()
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = prev_tf32
        return dict(K=K, K_score=Ks, batch=B, steps=measure, seconds=el, steps_per_s=measure/el,
                    model_samples_per_s=measure*K*B/el, core_samples_per_s=measure*(K+Ks)*B/el,
                    peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                    peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30, device_used_gib=(total-free)/2**30,
                    compile_seconds=compile_seconds, finite=bool(torch.isfinite(losses_v[:measure]).all()
                                                                  and torch.isfinite(losses_s[:measure]).all()))

    lrs.copy_(torch.as_tensor(lr_table(S), dtype=torch.float32))
    emaw.copy_(torch.as_tensor(ema_table(S), dtype=torch.float32))
    torch.cuda.synchronize()

    # trace inputs (normalized test rows) and holdout draws
    traces = []
    for m, d in zip(members, data):
        if m.trace is None:
            traces.append(None); continue
        x = torch.as_tensor(np.asarray(m.trace['x'], dtype=np.float32))
        x = ((x-d[3].reshape(1, -1))/d[4]).to(dev)
        traces.append(dict(x=x, lam=np.asarray(m.trace['lam'], dtype=np.float64),
                           ref=None if m.trace.get('ref') is None else np.asarray(m.trace['ref'], dtype=np.float64)))
    hd = {}
    for k, v in enumerate(validation):
        if v.shape not in hd:
            hd[v.shape] = holdout_draws(v.shape[0], v.shape[1], dev)
    for m in members:
        (Path(m.train_dir)/'checkpoints').mkdir(parents=True, exist_ok=True)
        (Path(m.train_dir)/'trace').mkdir(parents=True, exist_ok=True)
        (Path(m.train_dir)/'trace.jsonl').write_text('')

    ema_v = dict(zip(keys, ema[:Lv]))
    ema_s = dict(zip(keys, ema[Lv:])) if Ks else {}
    own = [{n: v for n, v in m.state_dict().items()} for m in models]   # buffers + untrained ball score core
    own = [{n: v.detach().clone() for n, v in o.items()} for o in own]
    overhead = dict(checkpoint_seconds=0.0, trace_seconds=0.0)

    def checkpoint(N):
        torch.cuda.synchronize()
        tf = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
        started = N > E
        try:
            for k, m in enumerate(members):
                t0 = time.time()
                j = jof.get(k)
                raw = _state(names, k, params_v, j, params_s, own[k])
                em = _state(names, k, ema_v, j, ema_s, own[k]) if started else None
                torch.save(dict(step=N, steps=S, name=m.name, cell=m.cell, seed=cfgs[k].seed,
                                gent_beta=cfgs[k].gent_beta, gent_nu=cfgs[k].gent_nu, raw=raw, ema=em,
                                normalization=dict(mean=data[k][3].clone(), scale=data[k][4]),
                                recipe_execution=EXECUTION),
                           Path(m.train_dir)/'checkpoints'/f'step{N:07d}.pt')
                t1 = time.time()
                overhead['checkpoint_seconds'] += t1-t0
                tr = traces[k]
                arrays = {}
                for kind, state in (('raw', raw), ('ema', em)):
                    if state is None:
                        continue
                    core = {n[5:]: v for n, v in state.items() if n.startswith('core.')}
                    models[k].core.load_state_dict(core)
                    models[k].eval()
                    row = dict(step=N, weights=kind,
                               holdout_fm_loss=holdout_fm_loss(models[k].core, validation[k], *hd[validation[k].shape]))
                    if tr is not None:
                        resp = response_curve(models[k], tr['x'], tr['lam'])
                        arrays[f'{kind}_response'] = resp.astype(np.float32)
                        row.update(lam=tr['lam'].tolist(), response_mean=resp.mean(0).tolist(),
                                   finite=bool(np.isfinite(resp).all()))
                        if tr['ref'] is not None:
                            err = resp-tr['ref']
                            row.update(mae=np.abs(err).mean(0).tolist(), signed_mean=err.mean(0).tolist(),
                                       mae_mean_over_lambda=float(np.abs(err).mean()))
                        else:
                            row.update(mae=None, signed_mean=None)
                    with open(Path(m.train_dir)/'trace.jsonl', 'a') as f:
                        f.write(json.dumps(row)+'\n')
                if arrays:
                    np.savez_compressed(Path(m.train_dir)/'trace'/f'step{N:07d}.npz', lam=traces[k]['lam'], **arrays)
                overhead['trace_seconds'] += time.time()-t1
        finally:
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf

    print_fn(f'winner pack K={K} (score heads {Ks}), params/model {nparams}, steps {S}, batch {B}, '
             f'warm-up+capture {compile_seconds:.1f}s, peak alloc {torch.cuda.max_memory_allocated()/2**30:.2f} GiB')
    t0 = time.time()
    bad = set()
    for i in range(S):
        graph.replay()
        N = i+1
        if N % log_every == 0 or N == S:
            seg_v = losses_v[max(0, N-log_every):N].mean(0).cpu().numpy()
            seg_s = losses_s[max(0, N-log_every):N, :Ks].mean(0).cpu().numpy() if Ks else np.zeros(0)
            nonfinite = sorted({k for k in range(K) if not np.isfinite(seg_v[k])}
                               | {sidx[j] for j in range(Ks) if not np.isfinite(seg_s[j])})
            new = [k for k in nonfinite if k not in bad]
            bad.update(nonfinite)
            el = time.time()-t0
            print_fn(f'  step {N}/{S}  velocity loss min/mean/max {np.nanmin(seg_v):.5f}/{np.nanmean(seg_v):.5f}/'
                     f'{np.nanmax(seg_v):.5f}  score loss min/mean/max '
                     + (f'{np.nanmin(seg_s):.5f}/{np.nanmean(seg_s):.5f}/{np.nanmax(seg_s):.5f}' if Ks else '-')
                     + f'  lr {lrs[i].item():.3e}  nonfinite models {len(nonfinite)}  {el:.0f}s  {N/el:.2f} steps/s')
            for k in new:
                print_fn(f'  NON-FINITE training loss: model {k} {members[k].name} before step {N}')
            if status is not None:
                status(dict(step=N, steps=S, seconds=el, steps_per_s=N/el, nonfinite=[members[k].name for k in sorted(bad)],
                            time=time.time()))
        if N % ckpt_every == 0 or N == S:
            c0 = time.time()
            checkpoint(N)
            print_fn(f'  checkpoint + trace at step {N}: {time.time()-c0:.1f}s')
    torch.cuda.synchronize()
    train_seconds = time.time()-t0

    # ---- final canonical checkpoints: model_state = EMA at step S, final_model_state = raw weights at step S
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    Lv_np = losses_v.cpu().numpy()
    Ls_np = losses_s[:, :Ks].cpu().numpy() if Ks else None
    lr_last = float(lr_table(S)[-1])
    results = []
    for k, (m, f, c, d) in enumerate(zip(members, fams, cfgs, data)):
        j = jof.get(k)
        per_step = np.stack([Lv_np[:, k], Ls_np[:, j] if j is not None else np.full(S, np.nan, np.float32)], 1)
        np.save(Path(m.train_dir)/'train_losses.npy', per_step.astype(np.float32))
        total = per_step[:, 0]+(per_step[:, 1] if j is not None else 0)
        info = dict(name=m.name, cell=m.cell, seed=c.seed, gent_beta=c.gent_beta, gent_nu=c.gent_nu, position=k,
                    pack_size=K, steps=S, train_seconds=train_seconds, compile_seconds=compile_seconds,
                    overhead_seconds_pack=overhead, recipe=recipe(S, ckpt_every), trainer_sha256=trainer_sha256(),
                    initial_validation_loss=initial[k], finite=bool(np.isfinite(total).all()))
        if k in bad or not np.isfinite(total).all():
            info['status'] = 'non_finite'
            (Path(m.train_dir)/'train.json').write_text(json.dumps(info, indent=1))
            results.append(None)
            continue
        raw = _state(names, k, params_v, j, params_s, own[k])
        em = _state(names, k, ema_v, j, ema_s, own[k])
        models[k].load_state_dict(em, strict=True)
        models[k].eval()
        value = T._validation_loss(f, models[k], validation[k], c, seed=c.seed+1_000_003)
        if not math.isfinite(value):
            info['status'] = 'non_finite_validation'
            (Path(m.train_dir)/'train.json').write_text(json.dumps(info, indent=1))
            results.append(None)
            continue
        metric = T.StepMetrics(step=S, examples_seen=S*B, train_loss=float(total.astype(np.float64).mean()),
                               validation_loss=value, learning_rate=lr_last)
        sha, _ = T._save_fixed_step_checkpoint(
            Path(m.checkpoint_path), family=f, model=models[k], config=c, history=(metric,), best_step=S,
            best_validation_loss=value, best_state=em, final_state=raw, initial_validation_loss=initial[k],
            normalization_mean=d[3], normalization_scale=d[4], preprocessing=d[5], preprocessing_sha256=d[6])
        if m.log_callback is not None:
            m.log_callback({**metric.to_dict(), 'best_step': S, 'best_validation_loss': value,
                            'parameter_count': nparams, 'validated': True, 'weights': 'ema_final',
                            'train_loss_scope': 'mean two-head loss over all S steps'})
        info.update(status='trained', checkpoint_sha256=sha, ema_final_validation_loss=value,
                    train_loss_last_2000=float(total[-2000:].mean()))
        (Path(m.train_dir)/'train.json').write_text(json.dumps(info, indent=1))
        results.append(info)
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = prev_tf32
    return dict(results=results, train_seconds=train_seconds, compile_seconds=compile_seconds,
                overhead=overhead, steps_per_s=S/train_seconds, peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
