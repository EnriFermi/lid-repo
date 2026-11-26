"""G3 (Gaussian cell): the protocol curves written by phase 2 from the staged winner weights vs independent computations
on the same weights through the seed-0 pilot path (lid_eval.py / lid_curves.curve: the core plugged into the pilot
rectified-flow NativeField, v2._prediction_curve(training.predict_lid, ...), 1000 test points, 29 lambdas, FP32).

  * Response (exact trace of the velocity head's posterior mean): pilot path, readout 'response', vs phase-2
    test_scale_curves.npz common_response;
  * Full: lid_eval.py computes the Gaussian rectified-flow Full = Response + ||(y - q)/lam||^2 (velocity head only),
    whereas the generalized-t cell's protocol Full = Response + ((y - q)/lam) . s(y) uses the second (score) core s
    for E[psi(Z) | y] = E[Z | y] (models.native_tasks.predict). So we report (a) lid_eval Full vs phase-2 Full (they
    differ by ((y - q)/lam) . ((y - q)/lam - s), the score head's disagreement with the velocity head) and (b) the
    two-head Full rebuilt here = pilot-path Response + ((y - q)/lam) . s(y) with q and s computed directly from the
    two staged cores, vs phase-2 Full.
Run in the main checkout environment, after lid_eval.py has written <out>/g1_ema.npz.
"""
import json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, '/home/coder/project/lid-repo/paper/notes/spiral_autoresearch_20261120')
import common
import lid_curves as lc
from models.point_residual_field import PointResidualCore
G = Path(__file__).resolve().parent
RUN = G/'g1/runs/b2_ninf/seed0/e1__e1_spiral_pca__coefficients'
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
ck = torch.load(RUN/'model.pt', map_location='cpu', weights_only=True)
vel = {k[5:]: v for k, v in ck['model_state'].items() if k.startswith('core.')}
sco = {k[11:]: v for k, v in ck['model_state'].items() if k.startswith('score_core.')}
mean = ck['normalization']['mean'].double().numpy(); scale = float(ck['normalization']['scale'])
cfg, cells = lc.inventory()
cell = next(c for c in cells if c.key == common.CELL)
test = lc.load_split(common.DATA, lc.dataset_spec(cell), 'test', representation=cell.representation, mmap_mode='r')
queries = np.asarray(test.features).reshape(len(test.features), -1)
res = lc.training.load_checkpoint(common.pilot_dir(0)/'model.pt', device='cuda')
assert np.allclose(res.normalization_mean.double().numpy(), mean) and res.normalization_scale == scale, 'normalization'
scales = lc.measurement.model_scales(res.config)
core = PointResidualCore(30, 512).cuda().eval(); core.load_state_dict(vel, strict=True)
score = PointResidualCore(30, 512).cuda().eval(); score.load_state_dict(sco, strict=True)
res.model.core = core
spec = lc.fc.prediction_spec('rectified_flow', lc.geometry('e1_spiral_pca', 'coefficients', (30,)), res.config)
resp = lc.v2._prediction_curve(lc.training.predict_lid, res, queries, np.asarray(scales), model=spec, seed=0,
                               batch_size=128, readout='response')
x = ((torch.as_tensor(queries, dtype=torch.float32)-res.normalization_mean.reshape(1, -1).float())/scale).cuda()
term = np.zeros_like(resp)
with torch.no_grad():
    for j, lam in enumerate(scales):
        t = torch.full((len(x),), 1/(1+lam), device='cuda', dtype=torch.float32)
        q = t[:, None]*x+(1-t)[:, None]*core(t[:, None]*x, 999.*t)
        s = score(t[:, None]*x, 999.*t)
        term[:, j] = (((x-q)/lam)*s).sum(1).double().cpu().numpy()
full2 = resp+term
z = np.load(RUN/'test_scale_curves.npz')
assert np.allclose(z['common_scales'], scales)
le = np.load(G/'g3/lid_eval/g1_ema.npz')
d = lambda a, b: dict(max_abs=float(np.abs(a-b).max()), mean_abs=float(np.abs(a-b).mean()),
                      max_rel=float((np.abs(a-b)/(np.abs(b)+1)).max()))
out = dict(response_pilot_path_vs_phase2=d(resp, z['common_response']),
           full_two_head_rebuilt_vs_phase2=d(full2, z['common_prediction']),
           full_lid_eval_gaussian_formula_vs_phase2=d(le['prediction'], z['common_prediction']),
           mean_full_by_lambda=dict(phase2=z['common_prediction'].mean(0).tolist(), lid_eval=le['prediction'].mean(0).tolist()))
print(json.dumps({k: v for k, v in out.items() if k != 'mean_full_by_lambda'}, indent=1))
(G/'g3/g3_gaussian_curves.json').write_text(json.dumps(out, indent=1))
