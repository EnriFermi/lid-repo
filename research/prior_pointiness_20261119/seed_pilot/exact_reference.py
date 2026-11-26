"""Exact (generator-based) reference posterior for the 7 coefficient tasks, and the per-seed error of the model's
Jacobian trace at every lambda of the grid.

The models are trained on the 30 PCA coefficients; the LID-Benchmarks generator (lid-repo/lid_benchmarks/generators/
utils/pca.py) defines each task's law in these coefficients explicitly, so the posterior of X given the observation
X + lam Z = x (Z ~ N(0, I_30)) is computed from the generating law itself, in raw coefficients with lam_raw = lam * scale
(the protocol normalisation is (c - mean)/scale with a scalar scale, so Full and trace are unchanged). For the posterior
X ~ p(. | X + lam Z = x):  Full_ref = E[||X - x||^2]/lam^2,  trace_ref = (E[||X - x||^2] - ||E[X] - x||^2)/lam^2 =
tr Cov[X]/lam^2 = tr of the Jacobian of the posterior mean.
  uniform   : X_1..20 iid U[-3, 3], rest 0 -> per-coordinate truncated normal (closed form)
  gaussian4 : 1/4 each N(c_k, 3^{-2k} I_5), c_k = (+-3, +-3, 0, 0, 0) -> Gaussian mixture posterior (closed form)
  sphere4   : 1/4 each uniform on the sphere of radius 3^{1-k} in R^6 around c_k -> von Mises-Fisher (Bessel, closed form)
  spiral    : t ~ U[1, 100], X = (sin t^2 / t, cos t^2 / t) -> quadrature over t, 4e7 nodes
  spaghetti : th ~ U[0, 2 pi), X_i = sin((i + 2) th), i < 20 -> quadrature over th, 1e7 nodes
  exp       : s ~ U[0, 8], th ~ U[0, 2 pi), X = (s - 4, 3e^{-s} sin th, 3e^{-s} cos th) -> th in closed form (I0, I1),
              quadrature over s, 2e6 nodes
  crescent  : X = 3u, (u1, u2) uniform on {u1^2 + u2^2 <= 1, u1^2 + (u2 - 0.1)^2 >= 0.899^2}, u3 ~ U[-1, 1]
              -> X3 truncated normal (closed form), (X1, X2) quadrature on a 2.5e-4 grid
Model side: saved test curves (Response = exact trace, Full) of the 5 seeds; same 1000 test points, same 29 lambdas.
Writes exact_reference.npz/json."""
import json, math, sys, time
from pathlib import Path
import numpy as np, torch
from scipy.special import ndtr, ive, gammaln
sys.path.insert(0, '/home/coder/project/lid-repo')
from experiments.fair_campaign import inventory, dataset_spec
from datasets.registry import load_split
from models import training
HERE = Path(__file__).resolve().parent; RUNS = HERE/'runs/rectified_flow'
DATA = Path('/home/coder/project/lid-repo/data/lid_benchmarks_exact/benchmarks')
dev = 'cuda'; f64 = torch.float64
CELLS = [('e1/e1_spiral_pca/coefficients', 'spiral', 'spiral'), ('e2/e2_uniform_pca/coefficients', 'uniform', 'uniform'),
         ('e6/e6_exp_pca/coefficients', 'exp', 'exp'), ('e7/e7_crescent_moon_radius3.0/coefficients', 'crescent', 'crescent'),
         ('e8/e8_gaussian4_pca/coefficients', 'gaussian4', 'gaussian4'), ('e8/e8_spaghetti_pca/coefficients', 'spaghetti', 'spaghetti'),
         ('e8/e8_sphere4_pca/coefficients', 'sphere4', 'sphere4')]
CENTERS = np.array([[3, 3], [-3, -3], [3, -3], [-3, 3]], dtype=float)
phi = lambda u: np.exp(-u*u/2)/math.sqrt(2*math.pi)


def trunc_normal(y, lam, lo=-3., hi=3.):
    """posterior of X ~ U[lo, hi] given X + lam Z = y: returns E[(X - y)^2], E[X] - y (elementwise)."""
    a, b = (lo - y)/lam, (hi - y)/lam
    Z = ndtr(b) - ndtr(a); dm = lam*(phi(a) - phi(b))/Z
    var = lam**2*(1 + (a*phi(a) - b*phi(b))/Z - ((phi(a) - phi(b))/Z)**2)
    return var + dm**2, dm


def ref_uniform(y, lam):
    e2, dm = trunc_normal(y[:, :20], lam)
    rest = (y[:, 20:]**2).sum(1)
    return e2.sum(1) + rest, (dm**2).sum(1) + rest


def ref_gaussian4(y, lam):
    yy = y[:, :5]; logw, A, M = [], [], []
    for k in range(4):
        c = np.zeros(5); c[:2] = CENTERS[k]; s2 = 9.0**(-k); v = s2 + lam**2
        logw.append(-0.5*((yy - c)**2).sum(1)/v - 2.5*np.log(v))
        m = c + s2/v*(yy - c); M.append(m); A.append(5*s2*lam**2/v + ((m - yy)**2).sum(1))
    logw = np.stack(logw); w = np.exp(logw - logw.max(0)); w /= w.sum(0)
    rest = (y[:, 5:]**2).sum(1)
    Em = sum(w[k][:, None]*M[k] for k in range(4))
    return (w*np.stack(A)).sum(0) + rest, ((Em - yy)**2).sum(1) + rest


def ref_sphere4(y, lam, p=6):
    yy = y[:, :p]; logw, A, M = [], [], []
    for k in range(4):
        c = np.zeros(p); c[:2] = CENTERS[k]; R = 3.0**(1 - k)
        d = yy - c; rho = np.linalg.norm(d, axis=1); kap = R*rho/lam**2
        small = kap < 1e-6; ks = np.where(small, 1.0, kap)
        logM = np.where(small, kap**2/(2*p), gammaln(p/2) + (p/2 - 1)*np.log(2/ks) + np.log(ive(p/2 - 1, ks)))   # + kap
        Ak = np.where(small, kap/p, ive(p/2, ks)/ive(p/2 - 1, ks))
        logw.append(-(rho - R)**2/(2*lam**2) + logM - np.where(small, kap, 0.0))   # -(rho^2+R^2)/2lam^2 + kap = -(rho-R)^2/2lam^2
        A.append(rho**2 + R**2 - 2*R*rho*Ak)
        M.append(c + (R*Ak/np.maximum(rho, 1e-300))[:, None]*d)
    logw = np.stack(logw); w = np.exp(logw - logw.max(0)); w /= w.sum(0)
    rest = (y[:, p:]**2).sum(1)
    Em = sum(w[k][:, None]*M[k] for k in range(4))
    return (w*np.stack(A)).sum(0) + rest, ((Em - yy)**2).sum(1) + rest


def quad_curve(G, y, lams, active, node_gap, full=False):
    """G (NG, a) nodes with uniform parameter density, max distance between neighbouring nodes <= node_gap; y (n, 30).
    For each lambda: nodes thinned to stride floor(lam/(8 node_gap)) (>= 8 nodes per lam), and only nodes with
    d^2 <= min d^2 + 80 lam^2 kept (the dropped weights are < e^-40 of the largest). full=True: no thinning/cut (check).
    Returns A = E||X - y||^2 and C = ||E X - y||^2, (n, L)."""
    n, L = len(y), len(lams)
    A, C = np.zeros((n, L)), np.zeros((n, L))
    G2 = (G*G).sum(1)
    for i in range(n):
        q = torch.as_tensor(y[i, :active], dtype=f64, device=dev); rest = float((y[i, active:]**2).sum())
        d2 = (G2 - 2*G@q + (q*q).sum()).clamp_min(0)
        for j, l in enumerate(lams):
            st = 1 if full else max(1, int(l/(8*node_gap)))
            dd, GG = d2[::st], G[::st]
            if not full:
                keep = dd <= dd.min() + 80*l*l
                dd, GG = dd[keep], GG[keep]
            w = torch.softmax(-dd/(2*l*l), 0)
            m = w@GG
            A[i, j] = float((w*dd).sum()) + rest; C[i, j] = float(((m - q)**2).sum()) + rest
        if i % 100 == 0:
            print(f'    query {i}/{n}', flush=True)
    return A, C


def ref_exp(y, lams, NG=2_000_000):
    s = (torch.arange(NG, dtype=f64, device=dev) + 0.5)*(8/NG)
    r = 3*torch.exp(-s); x0 = s - 4
    n, L = len(y), len(lams); A, C = np.zeros((n, L)), np.zeros((n, L))
    for i in range(n):
        y0 = float(y[i, 0]); rho = float(np.hypot(y[i, 1], y[i, 2])); rest = float((y[i, 3:]**2).sum())
        dx2 = (x0 - y0)**2
        for j, l in enumerate(lams):
            kap = r*rho/l**2
            logw = -(dx2 + (r - rho)**2)/(2*l*l) + torch.log(torch.special.i0e(kap))
            w = torch.softmax(logw, 0)
            A1 = torch.special.i1e(kap)/torch.special.i0e(kap)
            Es = dx2 + r*r + rho*rho - 2*r*rho*A1
            A[i, j] = float((w*Es).sum()) + rest
            C[i, j] = float((w*(x0 - y0)).sum())**2 + (float((w*r*A1).sum()) - rho)**2 + rest
    return A, C


def crescent_grid(h=2.5e-4):
    u = (torch.arange(int(6/h), dtype=f64, device=dev) + 0.5)*h - 3      # X1, X2 in [-3, 3]
    pts = []
    for a in range(0, len(u), 2000):
        X1 = u[a:a+2000, None].expand(-1, len(u)); X2 = u[None, :].expand(min(2000, len(u) - a), -1)
        v1, v2 = X1/3, X2/3
        mask = (v1**2 + v2**2 <= 1) & ((v1**2 + (v2 - 0.1)**2).sqrt() >= 0.899)
        pts.append(torch.stack([X1[mask], X2[mask]], 1))
    return torch.cat(pts)


def ref_crescent(y, lams, full=False):
    """(X1, X2): grid levels h = 2.5e-4 * 4^k; for each lambda the coarsest level with h <= lam/8 and the d^2 cut of
    quad_curve (node_gap = huge so no further thinning). X3: truncated normal (closed form)."""
    levels = [2.5e-4*4**k for k in range(4)]
    grids = {h: crescent_grid(h) for h in levels}
    y2 = np.concatenate([y[:, :2], np.zeros((len(y), 28))], 1)
    A12, C12 = np.zeros((len(y), len(lams))), np.zeros((len(y), len(lams)))
    for j, l in enumerate(lams):
        h = levels[0] if full else max([h for h in levels if h <= l/8] or [levels[0]])
        a, c = quad_curve(grids[h], y2, [l], 2, node_gap=1e9, full=full)
        A12[:, j], C12[:, j] = a[:, 0], c[:, 0]
    A, C = np.zeros_like(A12), np.zeros_like(A12)
    rest = (y[:, 3:]**2).sum(1)
    for j, l in enumerate(lams):
        e2, dm = trunc_normal(y[:, 2], l)
        A[:, j] = A12[:, j] + e2 + rest; C[:, j] = C12[:, j] + dm**2 + rest
    return A, C


def main():
    _, cells = inventory(); out = {}; arrays = {}
    for key, name, kind in CELLS:
        t0 = time.time()
        cell = next(c for c in cells if c.key == key); spec = dataset_spec(cell)
        te = np.asarray(load_split(DATA, spec, 'test', representation=cell.representation, mmap_mode='r').features, dtype=np.float64).reshape(-1, 30)
        d0 = RUNS/'seed0'/key.replace('/', '__')
        with np.load(d0/'test_predictions.npz') as z: qid, target = z['query_ids'], z['target']
        y = te[qid]
        scale = float(training.load_checkpoint(d0/'model.pt', device='cpu').normalization_scale)
        curves = [np.load(RUNS/f'seed{s}'/key.replace('/', '__')/'test_scale_curves.npz') for s in range(5)]
        lam = curves[0]['common_scales']; lr = lam*scale
        if kind in ('uniform', 'gaussian4', 'sphere4'):
            f = dict(uniform=ref_uniform, gaussian4=ref_gaussian4, sphere4=ref_sphere4)[kind]
            AC = [f(y, l) for l in lr]; A = np.stack([a for a, _ in AC], 1); C = np.stack([c for _, c in AC], 1)
        elif kind == 'spiral':
            t = (torch.arange(40_000_000, dtype=f64, device=dev) + 0.5)*(99/40_000_000) + 1
            G = torch.stack([torch.sin(t*t)/t, torch.cos(t*t)/t], 1); del t
            A, C = quad_curve(G, y, lr, 2, node_gap=2.3*99/40_000_000); del G
        elif kind == 'spaghetti':
            th = (torch.arange(10_000_000, dtype=f64, device=dev) + 0.5)*(2*math.pi/10_000_000)
            G = torch.stack([torch.sin((i + 2)*th) for i in range(20)], 1); del th
            A, C = quad_curve(G, y, lr, 20, node_gap=57.6*2*math.pi/10_000_000); del G
        elif kind == 'exp':
            A, C = ref_exp(y, lr)
        else:
            A, C = ref_crescent(y, lr)
        torch.cuda.empty_cache(); print(f'  {name}: reference done in {time.time()-t0:.0f}s', flush=True)
        Fref, Tref = A/lr[None]**2, (A - C)/lr[None]**2
        F = np.stack([c['common_prediction'] for c in curves]); T = np.stack([c['common_response'] for c in curves])
        mseT = ((T - Tref[None])**2).mean(1); mseF = ((F - Fref[None])**2).mean(1)      # (5, L)
        arrays[name] = dict(lam=lam, Fref=Fref, Tref=Tref, F=F, T=T)
        out[name] = dict(d=float(target[0]), lam=lam.tolist(), ref_full_mean=Fref.mean(0).tolist(), ref_trace_mean=Tref.mean(0).tolist(),
                         mse_trace=mseT.tolist(), mse_full=mseF.tolist())
        print(f"== {name} ({time.time()-t0:.0f}s)  d={target[0]:.0f}", flush=True)
        for j in range(0, len(lam), 2):
            print(f"  lam {lam[j]:9.4g}  ref Full {Fref[:, j].mean():7.3f} trace {Tref[:, j].mean():7.3f} | model Full mean by seed "
                  f"{np.round(F[:, :, j].mean(1), 2).tolist()} | MSE trace by seed {np.round(mseT[:, j], 3).tolist()}", flush=True)
        np.savez_compressed(HERE/'exact_reference.npz', **{f'{n}__{k}': v for n, a in arrays.items() for k, v in a.items()})
        (HERE/'exact_reference.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
