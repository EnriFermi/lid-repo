"""Error of each seed's Full LID and Jacobian trace against a reference computed from the data itself.

Reference posterior: for a test point x and scale lambda, the posterior of the empirical distribution of the
101 000 stored non-test points R = train (100 000, fit + holdout) + val (1000) in the protocol-normalised coordinates:
weights w_i = softmax_i(-||r_i - x||^2 / (2 lambda^2)) over r_i in R. Then, with X ~ the weighted posterior,
  Full_ref     = E_{X ~ w}[||X - x||^2] / lambda^2,
  Response_ref = tr Cov_{X ~ w}[X] / lambda^2  (= tr of the Jacobian of the posterior mean E_w[X] w.r.t. x).
The reference approximates the population posterior only where many points carry weight: ESS = 1/sum_i w_i^2.
Model side: the saved per-seed test curves (test_scale_curves.npz: common_prediction = Full, common_response =
Response = exact trace of the Jacobian of the model posterior mean), same 1000 test points, same 29 lambdas.
Per task, seed, lambda: MSE over test points with ESS >= ESS_MIN of (model - reference), for Full and Response.
Writes trace_error_vs_reference.npz/json."""
import json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, '/home/coder/project/lid-repo')
from experiments.fair_campaign import inventory, dataset_spec
from datasets.registry import load_split
from models import training
HERE = Path(__file__).resolve().parent; RUNS = HERE/'runs/rectified_flow'
DATA = Path('/home/coder/project/lid-repo/data/lid_benchmarks_exact/benchmarks')
CELLS = [('e1/e1_spiral_pca/coefficients', 'spiral'), ('e2/e2_uniform_pca/coefficients', 'uniform'),
         ('e6/e6_exp_pca/coefficients', 'exp'), ('e7/e7_crescent_moon_radius3.0/coefficients', 'crescent'),
         ('e8/e8_gaussian4_pca/coefficients', 'gaussian4'), ('e8/e8_spaghetti_pca/coefficients', 'spaghetti'),
         ('e8/e8_sphere4_pca/coefficients', 'sphere4')]
ESS_MIN = 100
dev = 'cuda'
_, cells = inventory(); out = {}; arrays = {}
for key, name in CELLS:
    cell = next(c for c in cells if c.key == key); spec = dataset_spec(cell)
    ld = lambda sp: np.asarray(load_split(DATA, spec, sp, representation=cell.representation, mmap_mode='r').features, dtype=np.float64).reshape(-1, 30)
    tr, va, te = ld('train'), ld('val'), ld('test')
    d0 = RUNS/'seed0'/key.replace('/', '__')
    with np.load(d0/'test_predictions.npz') as z: qid, target = z['query_ids'], z['target']
    res = training.load_checkpoint(d0/'model.pt', device='cpu')
    mu, sc = np.asarray(res.normalization_mean, dtype=np.float64).reshape(1, -1), float(res.normalization_scale)
    R = torch.as_tensor((np.concatenate([tr, va]) - mu)/sc, device=dev)
    Q = torch.as_tensor((te[qid] - mu)/sc, device=dev)
    curves = [np.load(RUNS/f'seed{s}'/key.replace('/', '__')/'test_scale_curves.npz') for s in range(5)]
    lam = curves[0]['common_scales']
    F = np.stack([c['common_prediction'] for c in curves]); Rs = np.stack([c['common_response'] for c in curves])  # (5, n, L)
    Fref = np.zeros((len(Q), len(lam))); Rref = np.zeros_like(Fref); ess = np.zeros_like(Fref)
    for a in range(0, len(Q), 50):
        q = Q[a:a+50]
        d2 = (q*q).sum(1, keepdim=True) - 2*q@R.T + (R*R).sum(1)[None]; d2 = d2.clamp_min(0)
        for j, l in enumerate(lam):
            w = torch.softmax(-d2/(2*l*l), 1)
            A = (w*d2).sum(1); B = w@R - q*w.sum(1, keepdim=True)
            Fref[a:a+50, j] = (A/l**2).cpu().numpy()
            Rref[a:a+50, j] = ((A - (B*B).sum(1))/l**2).cpu().numpy()
            ess[a:a+50, j] = (1/(w*w).sum(1)).cpu().numpy()
    ok = ess >= ESS_MIN                                                     # (n, L)
    def mse(M, ref):
        e = (M - ref[None])**2                                              # (5, n, L)
        return np.where(ok.sum(0) > 0, (e*ok[None]).sum(1)/np.maximum(ok.sum(0), 1), np.nan)   # (5, L)
    mF, mR = mse(F, Fref), mse(Rs, Rref)
    arrays[name] = dict(lam=lam, Fref=Fref, Rref=Rref, ess=ess, F=F, R=Rs)
    out[name] = dict(d=float(target[0]), lam=lam.tolist(), valid_share=ok.mean(0).tolist(),
                     ref_full_mean=[float(Fref[ok[:, j], j].mean()) if ok[:, j].any() else None for j in range(len(lam))],
                     mse_full=mF.tolist(), mse_response=mR.tolist())
    print(f"== {name} (d={target[0]:.0f}); reference points {len(R)}", flush=True)
    for j in range(0, len(lam), 2):
        print(f"  lam {lam[j]:9.4g}  valid {ok[:, j].mean():4.2f}  ref Full {out[name]['ref_full_mean'][j] if out[name]['ref_full_mean'][j] is None else round(out[name]['ref_full_mean'][j], 3)} | "
              f"MSE Full by seed {np.round(mF[:, j], 3).tolist()} | MSE trace by seed {np.round(mR[:, j], 3).tolist()}", flush=True)
np.savez_compressed(HERE/'trace_error_vs_reference.npz', **{f'{n}__{k}': v for n, a in arrays.items() for k, v in a.items()})
(HERE/'trace_error_vs_reference.json').write_text(json.dumps(out, indent=1))
