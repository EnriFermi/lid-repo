"""How much the Full LID of the 5 seeds differs at identical inputs (same 1000 test points, same lambda grid; the readout
is deterministic: exact Jacobian trace, no random draws). Per task:
  * spread of the test-mean curve: sd over seeds of m_s(lambda) = mean over test points of Full_s,i(lambda);
  * per-point spread: mean over test points of the sd over seeds of Full_s,i(lambda);
  * test MAE = mean over test points of |Full_s,i(lambda) - d| at (a) each seed's own holdout-selected lambda and
    (b) one shared lambda = argmin over the grid of the seed-mean holdout MAE (ties -> smaller lambda).
Writes lid_seed_spread.json."""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE/'runs/rectified_flow'
CELLS = [('e1__e1_spiral_pca__coefficients', 'spiral'), ('e2__e2_uniform_pca__coefficients', 'uniform'),
         ('e6__e6_exp_pca__coefficients', 'exp'), ('e7__e7_crescent_moon_radius3.0__coefficients', 'crescent'),
         ('e8__e8_gaussian4_pca__coefficients', 'gaussian4'), ('e8__e8_spaghetti_pca__coefficients', 'spaghetti'),
         ('e8__e8_sphere4_pca__coefficients', 'sphere4')]
out = {}
for cell, name in CELLS:
    T, H = [], []
    for s in range(5):
        with np.load(RUNS/f'seed{s}'/cell/'test_scale_curves.npz') as z:
            lam = z['common_scales']; T.append(z['common_prediction'])
        with np.load(RUNS/f'seed{s}'/cell/'holdout_curve.npz') as z:
            assert np.allclose(z['scales'], lam); H.append(z['prediction']); dh = z['target']
        with np.load(RUNS/f'seed{s}'/cell/'test_predictions.npz') as z:
            dt = z['target']
    T, H = np.stack(T), np.stack(H)                         # (seed, point, lambda)
    tmae, hmae = np.abs(T - dt[None, :, None]).mean(1), np.abs(H - dh[None, :, None]).mean(1)   # (seed, lambda)
    own = [int(np.flatnonzero(h == h.min())[0]) for h in hmae]
    sh = int(np.flatnonzero(hmae.mean(0) == hmae.mean(0).min())[0])
    curve_sd, point_sd = T.mean(1).std(0, ddof=1), T.std(0, ddof=1).mean(0)
    out[name] = dict(d=float(dt[0]), lam=lam.tolist(), curve_sd=curve_sd.tolist(), point_sd=point_sd.tolist(),
                     own_idx=own, own_mae=[float(tmae[s, j]) for s, j in enumerate(own)],
                     shared_idx=sh, shared_mae=tmae[:, sh].tolist())
    sel = lambda a: np.array([a[j] for j in own])
    print(f"{name:10s} d={dt[0]:.0f} | own lambda {np.round(lam[own], 3).tolist()} MAE {np.round(out[name]['own_mae'], 3).tolist()} | "
          f"shared lambda {lam[sh]:.3f} MAE {np.round(tmae[:, sh], 3).tolist()} | at shared lambda: curve sd {curve_sd[sh]:.3f}, "
          f"per-point sd {point_sd[sh]:.3f} | curve sd max over lambda {curve_sd.max():.3f} at {lam[curve_sd.argmax()]:.3g}")
(HERE/'lid_seed_spread.json').write_text(json.dumps(out, indent=1))
