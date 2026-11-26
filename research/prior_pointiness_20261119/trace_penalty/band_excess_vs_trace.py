"""Existing measurements only (no model is run): relate the per-band FM loss of the 5 rectified-flow seeds
(seed_pilot/loss_by_band.json: coordinate-mean squared velocity error on identical triples) to the Bayes floor and to
the trace error at clean test points (seed_pilot/exact_reference.npz).
  normalised loss  ||q_hat - x||^2/lam^2 = D * loss / (1 + lam)^2  (v-parametrisation: v_hat - v = (q_hat - x)(1 + lam)/lam)
  Bayes floor      E tr Cov[x|y]/lam^2, approximated here by the exact trace at CLEAN test points (the on-shell value
                   is not stored; this is an approximation), band-averaged over the grid lambdas inside the band
  excess           normalised loss - floor = E||q_hat - q||^2/lam^2
  Stein bound      |E_shell tr(J_hat - J)| <= sqrt(D * excess);  a uniform leak eps of the normal noise gives
                   excess = (D - d) eps^2 and trace error (D - d) eps = sqrt((D - d) * excess)."""
import json, numpy as np
from pathlib import Path
H = Path(__file__).resolve().parent; S = H.parent/'seed_pilot'
b = json.load(open(S/'loss_by_band.json')); e = json.load(open(S/'exact_reference.json')); z = np.load(S/'exact_reference.npz')
D = 30; out = {}
for name in b:
    lam = np.array(e[name]['lam']); d = e[name]['d']; T = z[f'{name}__T']; Tref = z[f'{name}__Tref']
    print(f'== {name}  d = {d:.0f}')
    for band in b[name]:
        lo, hi = band['lam']; m = (lam >= lo*0.999) & (lam <= hi*1.001)
        if not m.any() or hi > 1: continue
        floor = Tref[:, m].mean(); norm = D*band['mean']/(1 + np.sqrt(lo*hi))**2; exc = norm - floor
        err = T[:, :, m].mean((1, 2)) - Tref[:, m].mean()                      # per seed, mean over points and grid lambdas
        print(f"  lam {lo:g}-{hi:g}: normalised FM loss {norm:6.2f} (seed sd {D*band['sd']:.3f}) | floor {floor:5.2f} | excess {exc:+5.2f} | "
              f"sqrt((D-d) excess) {np.sqrt(max(exc, 0)*(D - d)):5.2f} | clean-point trace error by seed {np.round(err, 2).tolist()}")
        out[f'{name}/{lo:g}-{hi:g}'] = dict(normalised_loss=norm, seed_sd=D*band['sd'], floor=floor, excess=exc,
                                           leak_prediction=float(np.sqrt(max(exc, 0)*(D - d))), trace_error_by_seed=err.tolist())
json.dump(out, open(H/'band_excess_vs_trace.json', 'w'), indent=1)
