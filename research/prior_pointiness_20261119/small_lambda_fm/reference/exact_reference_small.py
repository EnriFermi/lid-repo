"""Exact posterior Full / Response LID of the spiral on the extended small-lambda grid (small_lambda_fm/lambda_grid.json).
Generator: s ~ U[1, 100], X = (sin s^2 / s, cos s^2 / s) in the data plane (the 28 other coordinates are 0 for x and y).
Posterior over s for a clean test point y: weights exp(-||G(s) - y||^2 / (2 lambda_raw^2)), uniform prior in s;
quadrature on windows around the query's own turn and every neighbouring turn within 12 lambda_raw radially (s_k = sqrt(s0^2 + 2 pi k)),
node spacing lambda_raw/80 in s (~lambda_raw/40 in arc length), window +-30 lambda_raw in s (~ +-60 lambda_raw in arc).
Full = E_post ||x - y||^2 / lambda_raw^2; Response = tr Cov_post / lambda_raw^2 (= tr dq/dy, Tweedie).
For lambda >= 0.0039 the global-grid reference (seed_pilot/exact_reference.npz) is used; the local quadrature is
checked against it at the 3 smallest protocol lambdas. Output: exact_reference_small.npz (lam, Fref, Tref (1000, 27), query_ids)."""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, '/home/coder/project/lid-repo')
from experiments.fair_campaign import inventory, dataset_spec
from datasets.registry import load_split
HERE = Path(__file__).resolve().parent; SP = HERE.parents[1]/'seed_pilot'
scale = 0.018260465934872627
_, cells = inventory(); cell = next(c for c in cells if c.key == 'e1/e1_spiral_pca/coefficients')
te = np.asarray(load_split(Path('/home/coder/project/lid-repo/data/lid_benchmarks_exact/benchmarks'), dataset_spec(cell), 'test',
                           representation=cell.representation, mmap_mode='r').features, dtype=np.float64).reshape(-1, 30)
with np.load(SP/'runs/rectified_flow/seed0/e1__e1_spiral_pca__coefficients/test_predictions.npz') as z: qid = z['query_ids']
assert np.abs(te[qid][:, 2:]).max() == 0
Y = te[qid][:, :2]; S0 = 1/np.hypot(*Y.T)
LAM = np.array(json.load(open(HERE.parent/'lambda_grid.json'))['lam'])


def local(i, lam, M=12):
    lr = lam*scale; y = Y[i]; nodes = []; ds = lr/80; half = 30*lr
    r0 = 1/S0[i]; s_lo = 1/(r0 + M*lr); s_hi = 1/(r0 - M*lr) if r0 > M*lr else 1e9      # turns within M*lambda radially
    k_lo = int(np.floor((s_lo**2 - S0[i]**2)/(2*np.pi))) - 1; k_hi = int(np.ceil((min(s_hi, 100.0)**2 - S0[i]**2)/(2*np.pi))) + 1
    for k in range(k_lo, k_hi + 1):
        sk2 = S0[i]**2 + 2*np.pi*k
        if sk2 < 1 or sk2 > 1e4: continue
        sk = np.sqrt(sk2); nodes.append(np.arange(max(1.0, sk - half), min(100.0, sk + half), ds))
    ss = np.concatenate(nodes)
    assert np.all(np.diff(np.sort(ss)) > 0.5*ds), 'windows overlap'
    G = np.stack([np.sin(ss**2)/ss, np.cos(ss**2)/ss], 1)
    d2 = ((G - y)**2).sum(1); w = np.exp(-(d2 - d2.min())/(2*lr*lr)); w /= w.sum()
    q = w @ G; full = (w*d2).sum()/lr**2; bias = ((q - y)**2).sum()/lr**2
    return full, full - bias


def row(i):
    return [local(i, l) for l in LAM[:17]]          # 14 new lambdas + 3 overlap checks


if __name__ == '__main__':
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 16) as p:
        out = np.array(p.map(row, range(len(Y)), chunksize=8))      # (1000, 17, 2)
    ref = np.load(SP/'exact_reference.npz'); lam_g = ref['spiral__lam']
    assert np.allclose(lam_g[:13], LAM[14:])
    Fg, Tg = ref['spiral__Fref'], ref['spiral__Tref']
    for j in range(3):
        dF = np.abs(out[:, 14 + j, 0] - Fg[:, j]); dT = np.abs(out[:, 14 + j, 1] - Tg[:, j])
        print(f"check lam {LAM[14 + j]:.4f}: local vs global |dFull| max {dF.max():.2e} mean {dF.mean():.2e}; |dResp| max {dT.max():.2e}")
    F = np.concatenate([out[:, :14, 0], Fg[:, :13]], 1); T = np.concatenate([out[:, :14, 1], Tg[:, :13]], 1)
    np.savez_compressed(HERE/'exact_reference_small.npz', lam=LAM, Fref=F, Tref=T, query_ids=qid, local_overlap=out[:, 14:])
    r = 1/S0
    for name, m in [('all', np.ones(len(r), bool)), ('centre r<0.1', r < 0.1), ('tail r>0.1', r >= 0.1)]:
        print(name, 'mean exact Full:', ' '.join(f'{LAM[j]:.1e}:{F[m, j].mean():.2f}' for j in range(0, 27, 2)))
