"""Check of the 4096-draw subset: unlearned fraction on ALL draws of heldout_loss.py (64 draws x 1000 points) for the two
cheap quadrature tasks (sphere4, gaussian4) and every source with complete models.

The model excess is heavy-tailed over draws (gauss_full: the top 1% of draws carry 54-72% of the Gaussian models' excess,
draws with t > 0.95 37-62%), so a 4096-draw subset tends to under-sample it.  This script measures, per model, U on the
64000 draws and compares it with the subset U of loss_normalized_table.json (same definitions as analysis.py: L0 and L*
direct on the same draws).
  --stage draws   (GPU, short) t, Z per source (same generators / seeds / chunking as heldout_loss.losses), Y per task,
                  model outputs -> full64k/
  --stage exact --sources a,b   (CPU) exact v*, s* for every draw -> full64k/exact_<task>_<src>.npz
  --stage report  -> full64k/report.json
"""
import argparse
import json
import math
import sys
import time

import numpy as np

import common as C

OUT = C.HERE/'full64k'
TASKS = ['sphere4', 'gaussian4']
N, DRAWS, CHUNK = 1000, 64, 16


def complete_sources():
    out = []
    for s in C.SOURCES:
        if all((C.GRID/'runs'/s/f'seed{k}'/C.KEY[t]/'complete.json').exists() for t in TASKS for k in (0, 1, 2)):
            out.append(s)
    return out


def stage_draws():
    import torch
    sys.path.insert(0, str(C.CODE))
    from models import training
    from safe_noise import safe_gent_noise
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    OUT.mkdir(exist_ok=True)
    xs = {t: torch.as_tensor(np.load(C.HERE/'gauss_full'/f'x_{t}.npz')['x'], device='cuda') for t in TASKS}
    for src in complete_sources():
        b, n = src[1:].split('_n')
        g = torch.Generator(device='cuda'); g.manual_seed(20261121)
        gr = torch.Generator(device='cuda'); gr.manual_seed(20261122)
        ts, zs = [], []
        for _ in range(DRAWS//CHUNK):
            t = 0.001+0.999*torch.rand(CHUNK*N, device='cuda', generator=g)
            z = safe_gent_noise(torch.randn(CHUNK*N, 30, device='cuda', generator=g), float(b), float(n), gr)
            ts.append(t); zs.append(z)
        t = torch.cat(ts); z = torch.cat(zs)
        np.savez(OUT/f'z_{src}.npz', z=z.cpu().numpy())
        if src == C.SOURCES[0] or not (OUT/'t.npy').exists():
            np.save(OUT/'t.npy', t.cpu().numpy())
        for task in TASKS:
            y = t[:, None]*xs[task].repeat(DRAWS, 1)+(1-t[:, None])*z
            np.savez(OUT/f'y_{task}_{src}.npz', y=y.cpu().numpy())
            for seed in (0, 1, 2):
                res = training.load_checkpoint(C.GRID/'runs'/src/f'seed{seed}'/C.KEY[task]/'model.pt', device='cuda')
                model = res.model.eval()
                with torch.no_grad():
                    mv = torch.cat([model(y[k:k+16000], 999*t[k:k+16000]) for k in range(0, len(y), 16000)]).cpu().numpy()
                    ms = (torch.cat([model.kernel_score_output(y[k:k+16000], 999*t[k:k+16000]) for k in range(0, len(y), 16000)]).cpu().numpy()
                          if src != 'binf_ninf' else None)
                if ms is None:
                    np.savez(OUT/f'out_{task}_{src}_seed{seed}.npz', velocity=mv)
                else:
                    np.savez(OUT/f'out_{task}_{src}_seed{seed}.npz', velocity=mv, score=ms)
        print(src, 'done', flush=True)


def stage_exact(srcs):
    import post_quad as PQ
    t = np.load(OUT/'t.npy').astype(np.float64)
    for task in TASKS:
        dr = C.load_draws(task)
        c, mean = float(dr['scale']), dr['mean'].astype(np.float64)
        for tag in srcs:
            out = OUT/f'exact_{task}_{tag}.npz'
            if out.exists():
                continue
            t0 = time.time()
            src = C.Src(tag)
            y = np.load(OUT/f'y_{task}_{tag}.npz')['y'].astype(np.float64)
            yr = mean+c*y/t[:, None]; lam = c*(1-t)/t
            B = len(y)
            vs_all = np.zeros((B, 30)); ss_all = np.zeros((B, 30)); fv_all = np.zeros(B); fs_all = np.zeros(B)
            ch = 2048
            for c0 in range(0, B, ch):
                sl = slice(c0, c0+ch)
                if task == 'sphere4':
                    mom = PQ.sphere4(src, yr[sl], lam[sl], 256)
                elif src.gaussian:
                    mom = PQ.gaussian4_closed(yr[sl], lam[sl])
                else:
                    mom = PQ.gaussian4(src, yr[sl], lam[sl], 8)
                vs, ss, fv, fs = C.finalize(mom, src, y[sl], t[sl], yr[sl], lam[sl], c, mean, C.SPAN[task])
                vs_all[sl], fv_all[sl] = vs, fv
                if ss is not None:
                    ss_all[sl], fs_all[sl] = ss, fs
            np.savez(out, vstar=vs_all, sstar=ss_all, floor_v=fv_all, floor_s=fs_all)
            print(task, tag, f'{time.time()-t0:.0f}s', flush=True)


def stage_report():
    tab = {r['rel']: r for r in json.loads((C.GRID/'loss_normalized_table.json').read_text())['models']}
    rows = []
    for task in TASKS:
        x = np.load(C.HERE/'gauss_full'/f'x_{task}.npz')['x'].astype(np.float64)
        xx = np.tile(x, (DRAWS, 1))
        for tag in complete_sources():
            ef = OUT/f'exact_{task}_{tag}.npz'
            if not ef.exists():
                continue
            src = C.Src(tag)
            E = np.load(ef); z = np.load(OUT/f'z_{tag}.npz')['z'].astype(np.float64)
            heads = [('velocity', xx-z, E['vstar'])]
            if src.has_score:
                heads.append(('score', C.score_target(src, z), E['sstar']))
            for seed in (0, 1, 2):
                M = np.load(OUT/f'out_{task}_{tag}_seed{seed}.npz')
                rel = f'{tag}/seed{seed}/{C.KEY[task]}'
                row = dict(rel=rel, task=task, src=tag, seed=seed)
                for head, T, e in heads:
                    m = M[head].astype(np.float64)
                    exc = ((m-e)**2).sum(1)/30
                    LsD = ((T-e)**2).sum(1)/30
                    L0d = ((T-T.mean(0))**2).sum(1)/30
                    A = exc.reshape(DRAWS, N)
                    U64 = float(exc.mean()/(L0d.mean()-LsD.mean()))
                    row[head] = dict(U_64k=U64, U_subset=tab[rel][head]['U'], exc_64k=float(exc.mean()),
                                     exc_subset=tab[rel][head]['exc'], top1pct_share=float(np.sort(exc)[-640:].sum()/exc.sum()),
                                     U_first256_all64=float(A[:, :256].mean()/(L0d.reshape(DRAWS, N)[:, :256].mean()-LsD.reshape(DRAWS, N)[:, :256].mean())))
                rows.append(row)
    summ = {}
    for task in TASKS:
        for head in ('velocity', 'score'):
            R = [r for r in rows if r['task'] == task and head in r]
            if not R:
                continue
            cell = {}
            for r in R:
                cell.setdefault(r['src'], []).append((r[head]['U_64k'], r[head]['U_subset']))
            srcs = sorted(cell)
            a = np.array([np.mean([v[0] for v in cell[s]]) for s in srcs]); b = np.array([np.mean([v[1] for v in cell[s]]) for s in srcs])
            ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
            rho = float(np.corrcoef(ra, rb)[0, 1])
            g = next(i for i, s in enumerate(srcs) if s == 'b2_ninf')
            summ[f'{task}/{head}'] = dict(n_cells=len(srcs), spearman_cells=rho,
                                          ratio_subset_over_64k=[float((b/a).min()), float(np.median(b/a)), float((b/a).max())],
                                          ratio_to_gauss_64k={s: float(a[i]/a[g]) for i, s in enumerate(srcs)},
                                          ratio_to_gauss_subset={s: float(b[i]/b[g]) for i, s in enumerate(srcs)})
            print(task, head, 'cells', len(srcs), 'Spearman', round(rho, 3), 'subset/64k ratio min/med/max',
                  [round(v, 2) for v in summ[f'{task}/{head}']['ratio_subset_over_64k']], flush=True)
    (OUT/'report.json').write_text(json.dumps(dict(summary=summ, models=rows), indent=1))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--stage', required=True); p.add_argument('--sources', default='')
    a = p.parse_args()
    if a.stage == 'draws':
        stage_draws()
    elif a.stage == 'exact':
        stage_exact(a.sources.split(',') if a.sources else complete_sources())
    else:
        stage_report()
