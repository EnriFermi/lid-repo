"""How small must lambda be for the exact Full LID of central spiral points to be ~1?
Exact posterior from the generator (t ~ U[1, 100], X = (sin t^2 / t, cos t^2 / t)), quadrature on local windows around
the query's own turn and +-K neighbouring turns (t_k = sqrt(t0^2 + 2 pi k)), node spacing lambda_raw / 40 in arc length.
Also the local model: equally dense parallel lines with spacing g (turn gap) -> Full = 1 + s^2 sum k^2 e^{-k^2 s^2/2} /
sum e^{-k^2 s^2/2}, s = g / lambda. Lambda in protocol units (lambda_raw = lambda * scale)."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, '/home/coder/project/lid-repo')
from experiments.fair_campaign import inventory, dataset_spec
from datasets.registry import load_split
HERE = Path(__file__).resolve().parent; scale = 0.018260465934872627
_, cells = inventory(); cell = next(c for c in cells if c.key == 'e1/e1_spiral_pca/coefficients')
te = np.asarray(load_split(Path('/home/coder/project/lid-repo/data/lid_benchmarks_exact/benchmarks'), dataset_spec(cell), 'test',
                           representation=cell.representation, mmap_mode='r').features, dtype=np.float64).reshape(-1, 30)
with np.load(HERE/'runs/rectified_flow/seed0/e1__e1_spiral_pca__coefficients/test_predictions.npz') as z: qid = z['query_ids']
y = te[qid][:, :2]; r = np.hypot(*y.T); t0 = 1/r
gap = (1/t0 - 1/np.sqrt(t0**2 + 2*np.pi))/scale            # protocol units

def lines(s, K=60):
    k = np.arange(-K, K + 1); w = np.exp(-0.5*(k*s)**2); return 1 + s*s*(k*k*w).sum()/w.sum()

def exact(i, lam, K=40):
    lr = lam*scale; q = y[i]; nodes = []
    for k in range(-K, K + 1):
        tk2 = t0[i]**2 + 2*np.pi*k
        if tk2 < 1 or tk2 > 1e4: continue
        tk = np.sqrt(tk2); dt = lr/40/2; half = 60*lr/2
        tt = np.arange(max(1, tk - half), min(100, tk + half), dt); nodes.append(tt)
    tt = np.concatenate(nodes); G = np.stack([np.sin(tt**2)/tt, np.cos(tt**2)/tt], 1)
    d2 = ((G - q)**2).sum(1); w = np.exp(-(d2 - d2.min())/(2*lr*lr)); w /= w.sum()
    return (w*d2).sum()/lr**2

centre = np.flatnonzero(r < 0.1)
pick = centre[np.argsort(gap[centre])[[10, len(centre)//2, len(centre) - 10]]]
for i in pick:
    print(f"point r={r[i]:.4f} (t={t0[i]:.1f}), turn gap {gap[i]:.2e}:")
    for lam in [3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5]:
        if lam*scale/80 < 1e-12: continue
        print(f"   lam {lam:.0e}: exact Full {exact(i, lam):.3f}   parallel-lines model {lines(gap[i]/lam):.3f}", flush=True)
# lambda needed: Full <= 1.1 and <= 1.01 in the parallel-lines model -> s* ; lambda* = gap / s*
ss = np.linspace(0.5, 8, 7501); f = np.array([lines(s) for s in ss])
s11 = ss[np.argmax(f <= 1.1)]; s101 = ss[np.argmax(f <= 1.01)]
print(f"parallel lines: Full <= 1.1 needs lambda <= gap/{s11:.2f}; Full <= 1.01 needs lambda <= gap/{s101:.2f}")
for name, g in [('centre r<0.1', r < 0.1), ('all points', np.ones_like(r, bool))]:
    need = gap[g]/s11
    print(f"{name}: lambda needed for Full<=1.1, percentiles 10/50/90: {np.percentile(need, [10, 50, 90])}; min {need.min():.2e}; "
          f"share already reachable at the smallest grid lambda 0.0039: {(need >= 0.0039).mean():.3f}")
for lam in [3e-4, 5e-5]:
    print(f"lambda {lam:g}: t = 1/(1+lambda) = {1/(1+lam):.6f}; share of training samples (t ~ U[0.001,1]) with smaller lambda: {lam/((1+lam)*0.999):.2e}")
