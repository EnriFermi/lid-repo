"""Gate: for the Gaussian source, the model excess on the 4096-draw subset must agree with heldout_loss.py's L minus the
Bayes floor computed on heldout_loss.py's OWN draws (all 64 draws x 1000 points; same generators and seeds).

  --stage draws   (GPU, seconds) regenerate t (64000,) and Z (64000, 30) exactly as heldout_loss.losses (4 chunks of 16 draws;
                  chunk k row j*1000 + i = draw 16k + j of point i; the Gaussian source draws no radius) and run the 21
                  Gaussian models on them -> gauss_full/draws.npz, gauss_full/out_<task>_seed<k>.npz
  --stage exact --task T   (CPU) exact v* for every one of the 64000 draws (Gaussian source; closed forms for gaussian4 and
                  uniform (product of truncated normals), quadrature for sphere4 / exp / spiral / spaghetti with relaxed
                  resolution (checked against the production subset, which is part of these draws), importance sampling with
                  2048 draws per mixture component for crescent) -> gauss_full/exact_<task>.npz
  --stage report  per Gaussian model: L_mine on the 64000 draws (must reproduce loss_table.json), L*_RB and L*_direct on
                  the same draws, exc_64k, cross_64k; gate: exc_subset (loss_normalized_table.json) vs L_heldout - L*_direct(64k)
                  -> gauss_full/report.json
"""
import argparse
import json
import math
import sys

import numpy as np

import common as C

OUT = C.HERE/'gauss_full'
N, DRAWS, CHUNK = 1000, 64, 16


def stage_draws():
    import torch
    sys.path.insert(0, str(C.CODE))
    from models import training
    from safe_noise import safe_gent_noise
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    OUT.mkdir(exist_ok=True)
    g = torch.Generator(device='cuda'); g.manual_seed(20261121)
    gr = torch.Generator(device='cuda'); gr.manual_seed(20261122)
    ts, zs = [], []
    for _ in range(DRAWS//CHUNK):
        t = 0.001+0.999*torch.rand(CHUNK*N, device='cuda', generator=g)
        z = safe_gent_noise(torch.randn(CHUNK*N, 30, device='cuda', generator=g), 2.0, math.inf, gr)
        ts.append(t); zs.append(z)
    t = torch.cat(ts); z = torch.cat(zs)
    np.savez_compressed(OUT/'draws.npz', t=t.cpu().numpy(), z=z.cpu().numpy())
    for task_dir in C.TASKS:
        task = C.SHORT[task_dir]
        dr = C.load_draws(task)
        run0 = C.GRID/'runs/b2_ninf/seed0'/task_dir
        ids = np.load(run0/'holdout_curve.npz')['query_ids']
        raw = np.load(C.CODE.parent.parent/'data/lid_benchmarks_exact/benchmarks'/str(dr['dataset'])/'train'/'coefficients.npy')[ids]
        rawt = torch.as_tensor(raw, dtype=torch.float32, device='cuda')
        mean = torch.as_tensor(dr['mean'], dtype=torch.float32, device='cuda').reshape(1, -1)
        x = (rawt-mean)/float(dr['scale'])
        assert torch.equal(x[:256].cpu(), torch.as_tensor(dr['x']))
        xx = x.repeat(DRAWS, 1)
        y = t[:, None]*xx+(1-t[:, None])*z
        np.savez_compressed(OUT/f'x_{task}.npz', x=x.cpu().numpy(), y=y.cpu().numpy())
        for seed in (0, 1, 2):
            res = training.load_checkpoint(C.GRID/'runs/b2_ninf'/f'seed{seed}'/task_dir/'model.pt', device='cuda')
            model = res.model.eval()
            with torch.no_grad():
                mv = torch.cat([model(y[k:k+16000], 999*t[k:k+16000]) for k in range(0, len(y), 16000)])
                ms = torch.cat([model.kernel_score_output(y[k:k+16000], 999*t[k:k+16000]) for k in range(0, len(y), 16000)])
            np.savez_compressed(OUT/f'out_{task}_seed{seed}.npz', velocity=mv.cpu().numpy(), score=ms.cpu().numpy())
        print(task, 'done', flush=True)


def stage_exact(task):
    import post_curves as PC
    import post_mc as PM
    import post_quad as PQ
    from scipy.stats import truncnorm
    dr = C.load_draws(task)
    D0 = np.load(OUT/'draws.npz'); X = np.load(OUT/f'x_{task}.npz')
    t = D0['t'].astype(np.float64); y = X['y'].astype(np.float64)
    c, mean = float(dr['scale']), dr['mean'].astype(np.float64)
    yr = mean+c*y/t[:, None]; lam = c*(1-t)/t
    src = C.Src('b2_ninf'); a = C.SPAN[task]
    B = len(y)
    vstar = np.zeros((B, 30)); floor_v = np.zeros(B); var_v = np.zeros(B)
    rng = np.random.default_rng(7)
    sp = PC.Spaghetti(nc=2**15) if task == 'spaghetti' else None
    ch = dict(sphere4=4096, gaussian4=8192, exp=256, crescent=32, uniform=4096, spiral=2000, spaghetti=2000)[task]
    for c0 in range(0, B, ch):
        sl = slice(c0, c0+ch)
        if task == 'gaussian4':
            mom = PQ.gaussian4_closed(yr[sl], lam[sl])
        elif task == 'uniform':
            yA = yr[sl, :20]; rest = (yr[sl, 20:]**2).sum(1); l = lam[sl][:, None]
            lo, hi = (-3-yA)/l, (3-yA)/l
            m = truncnorm.mean(lo, hi, loc=yA, scale=l); v = truncnorm.var(lo, hi, loc=yA, scale=l)
            v2 = (v+(m-yA)**2).sum(1)
            mom = dict(m=m, v2=v2, g0=np.ones(len(yA)), g1=m-yA, g2=v2+rest)
        elif task == 'sphere4':
            mom = PQ.sphere4(src, yr[sl], lam[sl], 256)
        elif task == 'exp':
            mom = PQ.exp_task(src, yr[sl], lam[sl], (96, 64))
        elif task == 'spiral':
            mom, _, _ = PC.spiral(src, yr[sl], lam[sl], h=0.8, cap=99/50_000)
        elif task == 'spaghetti':
            mom, _, _ = sp(src, yr[sl], lam[sl], h=0.8, cap=2*math.pi/25_000)
        else:
            mom = PM.mc_moments(task, src, yr[sl], lam[sl], 2048, rng)
            var_v[sl] = mom['var_m']/c**2/(1-t[sl])**2
        vs, ss, fv, fs = C.finalize(mom, src, y[sl], t[sl], yr[sl], lam[sl], c, mean, a)
        vstar[sl], floor_v[sl] = vs, fv
    # the production subset is part of these draws: draw j < 16 of point i < 256 = row j*1000 + i
    E = np.load(C.HERE/'exact'/task/'b2_ninf.npz')
    rows = (np.arange(16)[None, :]*N+np.arange(256)[:, None]).ravel()
    d = ((vstar[rows]-E['vstar'])**2).sum(1)/E['floor_v']
    np.savez_compressed(OUT/f'exact_{task}.npz', vstar=vstar, floor_v=floor_v, var_v=var_v,
                        subset_check_max_dv2_over_floor=d.max(), subset_check_mean_dv2_over_floor=d.mean())
    print(task, 'subset check: max |dv|^2/floor', d.max(), 'mean', d.mean(), flush=True)


def stage_report():
    tab = {r['rel']: r for r in json.loads((C.GRID/'loss_normalized_table.json').read_text())['models']}
    held = {r['rel']: r for r in json.loads((C.GRID/'loss_table.json').read_text())}
    D0 = np.load(OUT/'draws.npz'); z = D0['z'].astype(np.float64)
    rep = []
    for task_dir in C.TASKS:
        task = C.SHORT[task_dir]
        if not (OUT/f'exact_{task}.npz').exists():
            continue
        E = np.load(OUT/f'exact_{task}.npz'); x = np.load(OUT/f'x_{task}.npz')['x'].astype(np.float64)
        T = np.tile(x, (DRAWS, 1))-z
        e = E['vstar']; V = E['var_v']
        for seed in (0, 1, 2):
            rel = f'b2_ninf/seed{seed}/{task_dir}'
            m = np.load(OUT/f'out_{task}_seed{seed}.npz')['velocity'].astype(np.float64)
            L = ((m-T)**2).sum(1)/30
            LsD = (((T-e)**2).sum(1)-V)/30
            LsRB = E['floor_v']/30
            exc = (((m-e)**2).sum(1)-V)/30
            cross = (((T-e)*(e-m)).sum(1)+V)/30
            pp = lambda a: a.reshape(DRAWS, N).mean(0)        # noqa: E731  per-point means
            se = lambda a: float(pp(a).std(ddof=1)/math.sqrt(N))   # noqa: E731
            h = held[rel]; s = tab[rel]['velocity']
            diff = (h['velocity']-LsD.mean())-s['exc']
            se_diff = math.sqrt(se(exc+2*cross)**2+s['exc_se']**2)
            # score head (Gaussian: s* = E[Z | y] = y - t v*, target Z, Rao-Blackwellised floor t^2 floor_v)
            ys = np.load(OUT/f'x_{task}.npz')['y'].astype(np.float64); tt = D0['t'].astype(np.float64)
            es = ys-tt[:, None]*e
            ms = np.load(OUT/f'out_{task}_seed{seed}.npz')['score'].astype(np.float64)
            Vs = tt**2*V
            Ls_ = ((ms-z)**2).sum(1)/30; LsDs = (((z-es)**2).sum(1)-Vs)/30; excs = (((ms-es)**2).sum(1)-Vs)/30
            crs = (((z-es)*(es-ms)).sum(1)+Vs)/30
            ss = tab[rel]['score']
            dfs = (h['score']-LsDs.mean())-ss['exc']; sds = math.sqrt(se(excs+2*crs)**2+ss['exc_se']**2)
            score = dict(L_mine_64k=float(Ls_.mean()), L_heldout_loss_py=h['score'], Lstar_direct_64k=float(LsDs.mean()),
                         exc_64k=float(excs.mean()), cross_64k=float(crs.mean()), cross_64k_se=se(crs), exc_subset=ss['exc'],
                         gate_diff=float(dfs), gate_se=sds, gate_z=float(dfs/sds))
            rep.append(dict(rel=rel, score=score, L_mine_64k=float(L.mean()), L_heldout_loss_py=h['velocity'],
                            L_rel_diff=float(L.mean()/h['velocity']-1), Lstar_direct_64k=float(LsD.mean()),
                            Lstar_rb_64k=float(LsRB.mean()), Lstar_rb_64k_se=se(LsRB), exc_64k=float(exc.mean()), exc_64k_se=se(exc),
                            cross_64k=float(cross.mean()), cross_64k_se=se(cross), exc_subset=s['exc'], exc_subset_se=s['exc_se'],
                            heldoutL_minus_LstarD_64k=float(h['velocity']-LsD.mean()), gate_diff=float(diff), gate_se=se_diff,
                            gate_z=float(diff/se_diff), U_64k=float(exc.mean()/(s['L0']-LsRB.mean())), U_subset=s['U']))
            print(rel, {k: (round(v, 6) if isinstance(v, float) else v) for k, v in rep[-1].items() if k not in ('rel', 'score')},
                  {k: round(v, 6) for k, v in score.items()}, flush=True)
    (OUT/'report.json').write_text(json.dumps(rep, indent=1))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--stage', required=True); p.add_argument('--task', default='')
    a = p.parse_args()
    dict(draws=stage_draws, report=stage_report)[a.stage]() if a.stage != 'exact' else stage_exact(a.task)
