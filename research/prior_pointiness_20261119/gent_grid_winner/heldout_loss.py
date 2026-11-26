"""Held-out losses of the trained models of the winner grid -> loss_table.json.

For every complete cell: the downstream weights (runs/<rel>/model.pt = EMA at the last step, loaded with
models.training.load_checkpoint) on the cell's 1000 held-out source-train points (train/coefficients.npy rows
holdout_curve.npz query_ids, normalised with the checkpoint's mean/scale), 64 corruption draws per point from the
model's OWN noise source: t ~ U[0.001, 1], Z = safe_noise.safe_gent_noise(N(0, I_30) draw, beta, nu) (unit
coordinate variance), Y_t = t X + (1 - t) Z, condition 999 t. Per model one CUDA generator seeded 20261121 for t and
the Gaussian draws and a second one seeded 20261122 for the radius draws of the noise source, so t and the Gaussian
draws are identical across all models of a task (the radius draws would otherwise shift the first generator's
counter by a source-dependent amount). FP32, TF32 off.
  velocity loss = mean over points, draws and the 30 coordinates of (v(Y_t, 999 t) - (X - Z))^2
  score loss    = the same for the second head against kernel_score(Z) (not for the ball, which has no second head)
Also stored: standard error of each mean over the 1000 points, the mean training loss of the last 5000 steps
(train_losses.npy: raw weights, training batches) and the receipt's native_validation_loss (sum of both heads, one
draw per point) as cross-checks, and the trace log's velocity loss of the EMA weights at step 70000 on 64
Gaussian draws per point (equals the velocity loss here only for the Gaussian cell, up to draw noise).
trace_log_reproduced = that trace-log value recomputed here with the trace's own draws (winner_pack.holdout_draws /
holdout_fm_loss) on our points and weights; equal to the logged value up to float rounding for EVERY cell, it
confirms that the points, normalisation and weights here are the ones of the training run.
NOTE: the losses of different noise sources have different irreducible parts, so they are not a like-for-like
measure of model quality across sources.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
CODE = Path('/home/coder/project/lid-repo/worktrees/lid-gent-flow-20261120')
DATA = Path('/home/coder/project/lid-repo/data/lid_benchmarks_exact/benchmarks')
sys.path.insert(0, str(CODE)); sys.path.insert(0, str(HERE))
from models import training                                    # noqa: E402
from models.native_gent import kernel_score                    # noqa: E402
from safe_noise import safe_gent_noise                         # noqa: E402
from winner_pack import holdout_draws, holdout_fm_loss         # noqa: E402

DRAWS, CHUNK, SEED, RADIUS_SEED = 64, 16, 20261121, 20261122   # CHUNK draws per point in one forward pass
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False


@torch.no_grad()
def losses(model, x, beta, nu, has_score):
    g = torch.Generator(device='cuda'); g.manual_seed(SEED)
    gr = torch.Generator(device='cuda'); gr.manual_seed(RADIUS_SEED)
    n, d = x.shape
    lv, ls = torch.zeros(n, device='cuda', dtype=torch.float64), torch.zeros(n, device='cuda', dtype=torch.float64)
    xx = x.repeat(CHUNK, 1)                                    # CHUNK draws per forward: row j*n + i = point i
    for _ in range(DRAWS//CHUNK):
        t = 0.001+0.999*torch.rand(CHUNK*n, device='cuda', generator=g)
        z = safe_gent_noise(torch.randn(CHUNK*n, d, device='cuda', generator=g), beta, nu, gr)
        y = t[:, None]*xx+(1-t[:, None])*z; c = 999*t
        lv += (model(y, c)-(xx-z)).square().mean(1).double().view(CHUNK, n).sum(0)
        if has_score:
            ls += (model.kernel_score_output(y, c)-kernel_score(z, beta, nu)).square().mean(1).double().view(CHUNK, n).sum(0)
    lv, ls = lv/DRAWS, ls/DRAWS
    se = lambda a: float(a.std()/np.sqrt(n))
    return float(lv.mean()), se(lv), (float(ls.mean()) if has_score else None), (se(ls) if has_score else None)


def main():
    old = {r['rel']: r for r in json.loads((HERE/'loss_table.json').read_text())} if (HERE/'loss_table.json').is_file() else {}
    rows, cache, draws = [], {}, {}
    for c in sorted((HERE/'runs').glob('*/seed*/*/complete.json')):
        run = c.parent; rel = str(run.relative_to(HERE/'runs'))
        if rel in old:
            rows.append(old[rel]); continue
        src, seed, task = rel.split('/'); b, n = src[1:].split('_n')
        beta, nu = float(b), float(n)
        r = json.loads(c.read_text())
        ds = r['cell']['dataset']
        if ds not in cache:
            cache[ds] = np.load(DATA/ds/'train'/'coefficients.npy')
        ids = np.load(run/'holdout_curve.npz')['query_ids']
        res = training.load_checkpoint(run/'model.pt', device='cuda')
        model = res.model.eval()
        raw = torch.as_tensor(cache[ds][ids], dtype=torch.float32, device='cuda')
        mean = torch.as_tensor(np.asarray(res.normalization_mean), dtype=torch.float32, device='cuda').reshape(1, -1)
        x = (raw-mean)/float(res.normalization_scale)
        has_score = b != 'inf'
        lv, sv, ls, ss = losses(model, x, beta, nu, has_score)
        if not all(np.isfinite(v) for v in (lv, sv) + ((ls, ss) if has_score else ())):
            raise RuntimeError(f'non-finite held-out loss in {rel}')
        tl = np.load(HERE/'training'/rel/'train_losses.npy')[-5000:]
        last = [json.loads(l) for l in open(HERE/'training'/rel/'trace.jsonl')][-1]
        assert last['step'] == 70000 and last['weights'] == 'ema', (rel, last['step'], last['weights'])
        if x.shape not in draws:
            draws[x.shape] = holdout_draws(x.shape[0], x.shape[1], 'cuda')
        rows.append(dict(rel=rel, beta=b, nu=n, seed=int(seed[4:]), task=task.split('__')[1], velocity=lv, velocity_se=sv,
                         score=ls, score_se=ss, train_velocity_last5k=float(np.mean(tl[:, 0])),
                         train_score_last5k=float(np.nanmean(tl[:, 1])) if has_score else None,
                         native_validation_loss=r['native_validation_loss'],
                         trace_log_gaussian_fm_loss_ema70k=last['holdout_fm_loss'],
                         trace_log_reproduced=holdout_fm_loss(model.core, x, *draws[x.shape])))
        if len(rows) % 50 == 0:
            print(len(rows), rel, round(lv, 4), ls and round(ls, 4), flush=True)
    (HERE/'loss_table.json').write_text(json.dumps(rows, indent=1))
    print(len(rows), 'models ->', HERE/'loss_table.json')


if __name__ == '__main__':
    main()
