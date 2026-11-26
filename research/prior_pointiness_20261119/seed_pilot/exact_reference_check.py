"""Check: thinned + cut quadrature (exact_reference.py) vs full-grid quadrature on 3 test points per task
(spiral, spaghetti, crescent), all 29 lambdas. Prints the max relative difference of Full_ref and trace_ref."""
import math, sys
import numpy as np, torch
sys.path.insert(0, '.')
import exact_reference as er
from experiments.fair_campaign import inventory, dataset_spec
from datasets.registry import load_split
from models import training
_, cells = inventory()
for key, name, kind in [c for c in er.CELLS if c[2] in ('spiral', 'spaghetti', 'crescent')]:
    cell = next(c for c in cells if c.key == key); spec = dataset_spec(cell)
    te = np.asarray(load_split(er.DATA, spec, 'test', representation=cell.representation, mmap_mode='r').features, dtype=np.float64).reshape(-1, 30)
    d0 = er.RUNS/'seed0'/key.replace('/', '__')
    with np.load(d0/'test_predictions.npz') as z: qid = z['query_ids']
    y = te[qid][[0, 17, 333]]
    scale = float(training.load_checkpoint(d0/'model.pt', device='cpu').normalization_scale)
    lam = np.load(d0/'test_scale_curves.npz')['common_scales']; lr = lam*scale
    if kind == 'spiral':
        t = (torch.arange(40_000_000, dtype=er.f64, device=er.dev) + 0.5)*(99/40_000_000) + 1
        G = torch.stack([torch.sin(t*t)/t, torch.cos(t*t)/t], 1); gap = 2.3*99/40_000_000
        r1 = er.quad_curve(G, y, lr, 2, gap); r0 = er.quad_curve(G, y, lr, 2, gap, full=True)
    elif kind == 'spaghetti':
        th = (torch.arange(10_000_000, dtype=er.f64, device=er.dev) + 0.5)*(2*math.pi/10_000_000)
        G = torch.stack([torch.sin((i + 2)*th) for i in range(20)], 1); gap = 57.6*2*math.pi/10_000_000
        r1 = er.quad_curve(G, y, lr, 20, gap); r0 = er.quad_curve(G, y, lr, 20, gap, full=True)
    else:
        r1 = er.ref_crescent(y, lr); r0 = er.ref_crescent(y, lr, full=True)
    F1, F0 = r1[0]/lr**2, r0[0]/lr**2; T1, T0 = (r1[0] - r1[1])/lr**2, (r0[0] - r0[1])/lr**2
    print(f"{name}: max |Full diff| {np.abs(F1 - F0).max():.2e} (Full range {F0.min():.3g}..{F0.max():.3g}); max |trace diff| {np.abs(T1 - T0).max():.2e}", flush=True)
    print('   Full_ref of point 0 at lam idx 0,4,8,12,16,20:', np.round(F0[0, ::4], 3).tolist(), flush=True)
    torch.cuda.empty_cache()
