"""K independent rectified-flow models of the spiral "winner" recipe trained in ONE process (vmap packing).

Per model the math is that of paper/notes/spiral_autoresearch_20261120/train.py run with
  --arch canonical --tf32 --compile --batch 4096 --lr 3e-4 --schedule cosine --warmup 0.02 --final-lr-ratio 0.01
  --ema-decay 0.9998 --ema-start 0.75 --wd 1e-6 --clip 1.0 (betas 0.9/0.999, eps 1e-8):
  * network: the unchanged models.point_residual_field.PointResidualCore(30, 512), built on the CPU right after
    torch.manual_seed(seed) (same initialisation as train.py with the same seed);
  * objective: x ~ U(fit points of the model's task) with replacement, t ~ U[0.001, 1], z ~ N(0, I_D),
    x_t = t x + (1 - t) z, loss = mean over batch and coordinates of (v(x_t, 999 t) - (x - z))^2;
  * random draws: every model has its own CUDA generator seeded with its seed, drawing in train.py's order
    (randint(N), rand(B), randn(B, D)); so a model's draws depend only on (seed, task size, batch), not on its
    pack-mates, and K = 1 reproduces train.py's draw sequence exactly;
  * gradient clipping per model (clip_grad_norm_ semantics on that model's parameters only);
  * fused capturable AdamW over the stacked (K, ...) parameters: elementwise, so identical to K separate
    optimizers; LR schedule = train.py's lr_table / ema_table (imported read-only). Models may have different
    peak LRs (--lrs): models sharing a peak LR form one stacked tensor + one AdamW param group with its own LR
    table, and the groups are concatenated for the forward (no cat when the pack has one peak LR);
  * EMA per model (ema <- ema + w (p - ema), w = 1 before 75% of the steps, then 1 - 0.9998);
  * the whole step (draws, forward, backward, clip, AdamW, LR lookup, EMA, loss record) in one CUDA graph;
    forward + loss compiled with torch.compile (vmap inside) unless --no-compile.
Not bitwise equal to train.py: the vmapped forward runs batched GEMMs and different fused kernels, so rounding
differs from the first step on (the draws are the same for K = 1).

Outputs (--out DIR): result.json, train_losses.npy (steps x K, every step's batch loss of every model),
model_XXX.pt per model = dict(args, task, seed, index, ema_state, final_state, normalization) where ema_state /
final_state load into PointResidualCore(D, 512) (same keys as train.py's checkpoint with --arch canonical),
losses_holdout_XXX.npz (64 x n per-sample holdout losses on common.evaluate's shared draws).
--measure N: throughput only (LR table = 0, identical kernels), appended to --throughput-log.

  cd /home/coder/project/lid-repo && PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=0 \
    .venv/bin/python -B paper/notes/prior_pointiness_20261119/winner_recipe/packed_train.py \
    --tasks spiral --seeds 0-3 --steps 935000 --out <dir>
"""
import argparse
import copy
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.func import functional_call, stack_module_state, vmap

HERE = Path(__file__).resolve().parent
AUTORESEARCH = Path('/home/coder/project/lid-repo/paper/notes/spiral_autoresearch_20261120')
sys.path.insert(0, str(AUTORESEARCH))
import common  # noqa: E402  (also puts the repo root on sys.path)
import train as winner  # noqa: E402  read-only: lr_table / ema_table of the recipe
from models.point_residual_field import PointResidualCore  # noqa: E402

WIDTH = 512


# ----------------------------------------------------------------------------------------------- data
def load_cell_key(key, load_test=False):
    """common.load_cell() for any benchmark cell that has seed-pilot checkpoints: protocol fit/holdout partition
    (seed 0), holdout = the seed-0 pilot query_ids, normalization = the pilot checkpoints' (mean, scale)."""
    if key == common.CELL:
        return common.load_cell(load_test=load_test)
    cfg, cells = common.inventory()
    cell = next(c for c in cells if c.key == key)
    spec = common.dataset_spec(cell)
    loaded = common.load_split(common.DATA, spec, 'train', representation=cell.representation, mmap_mode='r')
    raw = np.asarray(loaded.features).reshape(len(loaded.features), -1).astype(np.float64)
    part = common.v1.partition_source_train(raw, loaded.lid, selection=cfg['campaign']['selection'], seed=0)
    pilot = lambda s: common.PILOT/f'seed{s}'/key.replace('/', '__')
    with np.load(pilot(0)/'holdout_curve.npz') as z:
        qids = np.asarray(z['query_ids'])
    assert np.array_equal(qids, part.selection_indices[:len(qids)]), f'{key}: holdout ids differ from the partition'
    norm = None
    for s in range(5):
        ck = torch.load(pilot(s)/'model.pt', map_location='cpu', weights_only=False)
        mean = np.asarray(torch.as_tensor(ck['normalization']['mean']).double().reshape(-1))
        scale = float(ck['normalization']['scale'])
        if norm is None:
            norm = (mean, scale)
        else:
            assert np.array_equal(norm[0], mean) and norm[1] == scale, f'{key}: pilot normalizations differ'
    mean, scale = norm
    out = dict(fit=(raw[part.fit_indices] - mean)/scale, holdout=(raw[qids] - mean)/scale, mean=mean, scale=scale,
               fit_ids=part.fit_indices, holdout_ids=qids)
    if load_test:
        test = common.load_split(common.DATA, spec, 'test', representation=cell.representation, mmap_mode='r')
        out['test'] = (np.asarray(test.features).reshape(len(test.features), -1).astype(np.float64) - mean)/scale
    return out


def task_key(name):
    return common.CELL if name == 'spiral' else name


def parse_ints(tokens):
    """'0-3' -> 0, 1, 2, 3; '5' -> 5; commas allowed (non-negative ints only)."""
    out = []
    for tok in tokens:
        for part in filter(None, str(tok).split(',')):
            lo_, _, hi_ = part.partition('-')
            out += list(range(int(lo_), int(hi_ or lo_) + 1))
    return out


# ----------------------------------------------------------------------------------------------- packing
def per_model_clip(grads, max_norm):
    """torch.nn.utils.clip_grad_norm_(foreach=True) semantics independently for every leading (model) index:
    per-tensor norms of model k's gradient slices, their 2-norm, coef = min(1, max_norm/(norm + 1e-6)).
    Multi-tensor kernels over the K x L slices (a per-leaf loop costs ~80 launches: 15% of a K = 1 step)."""
    K = grads[0].shape[0]
    per = [[g[k] for g in grads] for k in range(K)]
    norms = torch._foreach_norm([t for lst in per for t in lst])
    total = torch.linalg.vector_norm(torch.stack(norms).view(K, len(grads)), 2, dim=1)
    coef = (max_norm/(total + 1e-6)).clamp(max=1.0)
    for k in range(K):
        torch._foreach_mul_(per[k], coef[k])
    return total


def model_state(names, stacked, buffers, k):
    """State dict of model k in PointResidualCore's key order (parameters by stacked slice, buffers shared)."""
    return {n: (stacked[n][k] if n in stacked else buffers[n]).detach().cpu().clone() for n in names}


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--tasks', nargs='+', default=['spiral'], help="cell keys or 'spiral'; one entry is broadcast")
    p.add_argument('--seeds', nargs='+', default=['0'], help="ints or ranges like 0-31; one entry is broadcast")
    p.add_argument('--batch', type=int, default=4096); p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--lrs', type=float, nargs='+', help='per-model peak LR (overrides --lr; one entry is broadcast)')
    p.add_argument('--wd', type=float, default=1e-6); p.add_argument('--clip', type=float, default=1.0)
    p.add_argument('--warmup', type=float, default=0.02); p.add_argument('--final-lr-ratio', type=float, default=0.01)
    p.add_argument('--ema-decay', type=float, default=0.9998); p.add_argument('--ema-start', type=float, default=0.75)
    p.add_argument('--steps', type=int); p.add_argument('--measure', type=int, default=0)
    p.add_argument('--out', type=Path); p.add_argument('--log-every', type=int, default=20000)
    p.add_argument('--no-compile', action='store_true'); p.add_argument('--no-tf32', action='store_true')
    p.add_argument('--eval-splits', nargs='*', default=['holdout'], choices=['holdout', 'test'])
    p.add_argument('--throughput-log', type=Path, default=HERE/'throughput.jsonl')
    p.add_argument('--label', default='')
    a = p.parse_args()
    if not a.measure and (a.steps is None or a.out is None):
        p.error('training needs --steps and --out (or use --measure N)')

    tasks, seeds, peak = [task_key(t) for t in a.tasks], parse_ints(a.seeds), a.lrs or [a.lr]
    K = max(len(tasks), len(seeds), len(peak))
    tasks, seeds, peak = [x*K if len(x) == 1 else x for x in (tasks, seeds, peak)]
    if not len(tasks) == len(seeds) == len(peak) == K:
        p.error(f'{len(tasks)} tasks, {len(seeds)} seeds, {len(peak)} peak LRs')
    # models sharing a peak LR are stored contiguously: one stacked tensor and one AdamW param group per peak LR;
    # internal position i holds the model given at position perm[i] on the command line
    peaks = list(dict.fromkeys(peak))
    perm = sorted(range(K), key=lambda k: peaks.index(peak[k]))
    tasks, seeds, peak = [[x[k] for k in perm] for x in (tasks, seeds, peak)]
    bounds = [(peak.index(v), K - peak[::-1].index(v)) for v in peaks]
    B = a.batch
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = not a.no_tf32; torch.backends.cudnn.allow_tf32 = not a.no_tf32
    dev = torch.device('cuda')

    # ---- data: one copy per distinct task, model k samples rows offset[k] + [0, N_k)
    need_test = (not a.measure) and 'test' in a.eval_splits
    cells = {t: load_cell_key(t, load_test=need_test) for t in dict.fromkeys(tasks)}
    dims = {c['fit'].shape[1] for c in cells.values()}
    if len(dims) != 1:
        raise ValueError(f'tasks of one pack must share the dimension, got {dims}')
    D = dims.pop()
    order = list(cells)
    starts = np.cumsum([0] + [len(cells[t]['fit']) for t in order])
    flat = torch.as_tensor(np.concatenate([cells[t]['fit'] for t in order]), dtype=torch.float32, device=dev)
    sizes = [len(cells[t]['fit']) for t in tasks]
    offsets = torch.tensor([int(starts[order.index(t)]) for t in tasks], device=dev)[:, None]

    # ---- K models, each initialised exactly as train.py does for its seed
    models = []
    for s in seeds:
        torch.manual_seed(s)
        models.append(PointResidualCore(D, WIDTH).cuda())
    names = list(models[0].state_dict())
    params, stacked_buffers = stack_module_state(models)
    buffers = {n: b[0] for n, b in stacked_buffers.items()}
    assert all(torch.equal(b, b[:1].expand_as(b)) for b in stacked_buffers.values()), 'buffers differ across models'
    keys = list(params)
    if len(bounds) == 1:
        groups = [params]
    else:
        groups = [{n: params[n][s:e].detach().clone().requires_grad_() for n in keys} for s, e in bounds]
    group_leaves = [[g[n] for n in keys] for g in groups]
    leaves = [q for gl in group_leaves for q in gl]
    nparams = sum(q[0].numel() for q in group_leaves[0])
    base = copy.deepcopy(models[0]).to('meta')
    del models, params

    def stacked_params():
        """(K, ...) parameters for the vmapped forward (a cat over the peak-LR groups if there are several)."""
        return groups[0] if len(groups) == 1 else {n: torch.cat([g[n] for g in groups]) for n in keys}

    def one(pp, bb, x, c):
        return functional_call(base, (pp, bb), (x, c))

    batched = vmap(one, in_dims=(0, None, 0, 0))

    def pack_loss(pp, bb, xt, cond, target):
        return (batched(pp, bb, xt, cond) - target).square().mean((1, 2))

    loss_fn = pack_loss if a.no_compile else torch.compile(pack_loss, dynamic=False)

    gens = []
    for s in seeds:
        g = torch.Generator(device=dev); g.manual_seed(s); gens.append(g)

    S = a.steps if not a.measure else a.measure + 64
    lr_ts = [torch.tensor(v, device=dev) for v in peaks]
    opt = torch.optim.AdamW([dict(params=gl, lr=lt) for gl, lt in zip(group_leaves, lr_ts)], lr=lr_ts[0],
                            betas=(0.9, 0.999), eps=1e-8, weight_decay=a.wd, fused=True, capturable=True)
    lrs = torch.zeros(len(peaks), S, device=dev)  # LR table per peak-LR group
    emaw = torch.ones(S, device=dev)
    ema = [q.detach().clone() for q in leaves]
    step = torch.zeros((), dtype=torch.long, device=dev)
    losses = torch.zeros(S, K, device=dev)
    lo, hi = common.TIME_MIN, common.TIME_MAX

    def train_step():
        idx = torch.stack([torch.randint(n, (B,), device=dev, generator=g) for n, g in zip(sizes, gens)])
        u = torch.stack([torch.rand(B, device=dev, generator=g) for g in gens])
        z = torch.stack([torch.randn(B, D, device=dev, generator=g) for g in gens])
        x = flat[idx + offsets]
        t = lo + (hi - lo)*u
        xt = t[..., None]*x + (1 - t)[..., None]*z
        loss = loss_fn(stacked_params(), buffers, xt, 999*t, x - z)
        loss.sum().backward()
        if a.clip > 0:
            for gl in group_leaves:
                per_model_clip([q.grad for q in gl], a.clip)
        si = step.view(1)
        now = lrs.index_select(1, si).squeeze(1)
        for g_, lt in enumerate(lr_ts):
            lt.copy_(now[g_])
        opt.step()
        diff = torch._foreach_sub(leaves, ema)
        torch._foreach_mul_(diff, emaw.index_select(0, si).squeeze(0))
        torch._foreach_add_(ema, diff)
        losses.index_copy_(0, si, loss.detach().view(1, K))
        step.add_(1)

    init = [q.detach().clone() for q in leaves]

    def reset():
        with torch.no_grad():
            for q, q0, e in zip(leaves, init, ema):
                q.copy_(q0); e.copy_(q0)
            for st in opt.state.values():
                for v in st.values():
                    if torch.is_tensor(v):
                        v.zero_()
        step.zero_(); losses.zero_()
        torch.cuda.synchronize()

    # warm-up (compiles; LR table = 0, so parameters stay), capture, reset optimizer state / EMA (as train.py)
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
    compile_seconds = time.time() - t_c0

    if a.measure:
        for _ in range(50):
            graph.replay()
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(a.measure):
            graph.replay()
        torch.cuda.synchronize(); el = time.time() - t0
        free, total = torch.cuda.mem_get_info()
        rec = dict(label=a.label, K=K, batch=B, compile=not a.no_compile, tf32=not a.no_tf32, steps=a.measure,
                   seconds=el, steps_per_s=a.measure/el, samples_per_s=a.measure*K*B/el,
                   peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                   peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                   device_used_gib=(total - free)/2**30, compile_seconds=compile_seconds, params_per_model=nparams,
                   finite=bool(torch.isfinite(losses[:a.measure]).all()))
        with open(a.throughput_log, 'a') as f:
            f.write(json.dumps(rec) + '\n')
        print(json.dumps(rec), flush=True)
        return

    ns = argparse.Namespace(lr=a.lr, schedule='cosine', warmup=a.warmup, final_lr_ratio=a.final_lr_ratio,
                            decay=8000, ema_decay=a.ema_decay, ema_start=a.ema_start)
    for g_, v in enumerate(peaks):
        lrs[g_].copy_(torch.as_tensor(winner.lr_table(argparse.Namespace(**(vars(ns) | dict(lr=v))), S),
                                      dtype=torch.float32))
    emaw.copy_(torch.as_tensor(winner.ema_table(ns, S), dtype=torch.float32))
    torch.cuda.synchronize()

    out = a.out; out.mkdir(parents=True, exist_ok=True)
    print(f'pack K={K}: peak LRs {peaks}, params/model {nparams}, steps {S}, batch {B}, compile {not a.no_compile}, '
          f'warm-up+capture {compile_seconds:.1f}s', flush=True)
    t0 = time.time()
    for i in range(S):
        graph.replay()
        if (i + 1) % a.log_every == 0 or i + 1 == S:
            seg = losses[max(0, i + 1 - a.log_every):i + 1].mean(0).cpu().numpy()
            print(f'  step {i+1}/{S}  train loss (last {a.log_every}) min/mean/max over models '
                  f'{np.nanmin(seg):.5f}/{np.nanmean(seg):.5f}/{np.nanmax(seg):.5f}  lr {"/".join(f"{v:.2e}" for v in lrs[:, i].tolist())}  '
                  f'nonfinite models {int((~np.isfinite(seg)).sum())}  {time.time()-t0:.0f}s', flush=True)
    torch.cuda.synchronize(); train_seconds = time.time() - t0

    # ---- evaluation: EMA weights at the last step, uncompiled PointResidualCore, fp32 without TF32
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    L = np.empty((S, K), dtype=np.float32)
    L[:, perm] = losses.cpu().numpy()  # columns in command-line order
    np.save(out/'train_losses.npy', L)
    nk = len(keys)
    members = []
    for i in range(K):
        g_ = peaks.index(peak[i]); j = i - bounds[g_][0]; k = perm[i]
        ema_d, raw_d = dict(zip(keys, ema[g_*nk:(g_ + 1)*nk])), groups[g_]
        es, fs = model_state(names, ema_d, buffers, j), model_state(names, raw_d, buffers, j)
        evalm = PointResidualCore(D, WIDTH).cuda().eval(); evalm.load_state_dict(es, strict=True)
        rec = dict(index=k, task=tasks[i], seed=seeds[i], lr=peak[i],
                   train_loss_last=float(L[S - min(S, 2000):, k].mean()),
                   finite=bool(np.isfinite(L[:, k]).all()))
        for split in a.eval_splits:
            m, ls, _ = common.evaluate(lambda x, c: evalm(x, c), cells[tasks[i]][split])
            np.savez_compressed(out/f'losses_{split}_{k:03d}.npz', ls=ls.astype(np.float32))
            rec[f'{split}_loss'] = m
        torch.save(dict(args=vars(a) | dict(out=str(a.out), throughput_log=str(a.throughput_log)), task=tasks[i],
                        seed=seeds[i], lr=peak[i], index=k, ema_state=es, final_state=fs,
                        normalization=dict(mean=cells[tasks[i]]['mean'], scale=cells[tasks[i]]['scale'])),
                   out/f'model_{k:03d}.pt')
        members.append(rec)
    members.sort(key=lambda r: r['index'])
    res = dict(K=K, batch=B, steps=S, params_per_model=nparams, compile=not a.no_compile, tf32=not a.no_tf32,
               train_seconds=train_seconds, steps_per_s=S/train_seconds, samples_per_s=S*K*B/train_seconds,
               compile_seconds=compile_seconds, peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
               args=vars(a) | dict(out=str(a.out), throughput_log=str(a.throughput_log)), members=members)
    json.dump(res, open(out/'result.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ('args', 'members')}), flush=True)
    for r in members:
        print('  ' + json.dumps(r), flush=True)


if __name__ == '__main__':
    main()
