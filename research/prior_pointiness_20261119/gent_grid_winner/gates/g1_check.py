"""G1: velocity head of the two-head winner pack (Gaussian cell, spiral, seed 0) vs winner_recipe/packed_train.py
(single head, same seed and steps): holdout FM loss on the 64 fixed draws per point (common.evaluate), EMA at the last
step and raw final weights, paired difference over the 1000 holdout points; step-1 training loss (equal draws check).
Run in the main checkout environment (common.py)."""
import json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, '/home/coder/project/lid-repo/paper/notes/spiral_autoresearch_20261120')
import common
from models.point_residual_field import PointResidualCore
G = Path(__file__).resolve().parent/'g1'
mine = torch.load(G/'runs/b2_ninf/seed0/e1__e1_spiral_pca__coefficients/model.pt', map_location='cpu', weights_only=True)
ref = torch.load(G/'ref_packed_train/model_000.pt', map_location='cpu', weights_only=False)
cell = common.load_cell()
def core(state):
    m = PointResidualCore(30, 512).cuda().eval(); m.load_state_dict(state, strict=True); return m
out = {}
for kind, a, b in (('ema_final', {k[5:]: v for k, v in mine['model_state'].items() if k.startswith('core.')}, ref['ema_state']),
                   ('raw_final', {k[5:]: v for k, v in mine['final_model_state'].items() if k.startswith('core.')}, ref['final_state'])):
    la, lsa, _ = common.evaluate(core(a), cell['holdout']); lb, lsb, _ = common.evaluate(core(b), cell['holdout'])
    d, se = common.paired(lsa, lsb)
    out[kind] = dict(two_head=la, single_head=lb, diff=la-lb, paired_se=se)
lt = np.load(G/'training/b2_ninf/seed0/e1__e1_spiral_pca__coefficients/train_losses.npy')
lr_ = np.load(G/'ref_packed_train/train_losses.npy')
out['step1_velocity_loss'] = dict(two_head=float(lt[0, 0]), single_head=float(lr_[0, 0]))
out['train_velocity_loss_last2000'] = dict(two_head=float(lt[-2000:, 0].mean()), single_head=float(lr_[-2000:, 0].mean()))
out['first_steps_rel_diff'] = [float(abs(lt[i, 0]-lr_[i, 0])/lr_[i, 0]) for i in (0, 1, 2, 10, 100, 1000)]
res = json.load(open(G/'ref_packed_train/result.json'))
out['packed_train_result_holdout_loss'] = res['members'][0]['holdout_loss']
print(json.dumps(out, indent=1))
(G/'g1_result.json').write_text(json.dumps(out, indent=1))
