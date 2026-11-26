"""G1 helper: the velocity core of NativeGenTFlow built as winner_pack.py builds it (seed_everything(seed) + the
canonical builder) equals PointResidualCore(30, 512) built right after torch.manual_seed(seed) (packed_train.py), and
the score core starts as a copy of it.  Run with the worktree on sys.path."""
import dataclasses, json, sys
import torch
CODE = '/home/coder/project/lid-repo/worktrees/lid-gent-flow-20261120'
sys.path.insert(0, CODE)
sys.path.insert(1, '/home/coder/project/lid-repo/paper/notes/prior_pointiness_20261119/gent_grid_winner')
from experiments import fair_campaign as fc
from experiments.fair_protocol import geometry
from models import training as T
from models.point_residual_field import PointResidualCore
import winner_pack as W
_, cells = fc.inventory()
cell = next(c for c in cells if c.key == 'e1/e1_spiral_pca/coefficients')
spec = fc.dataset_spec(cell)
geo = geometry(cell.dataset, cell.representation, spec.expected_shapes[cell.representation])
out = {}
for seed in (0, 1, 2):
    cfg, _ = fc.resolve('rectified_flow', geo, rank=30, device='cuda')
    cfg = dataclasses.replace(cfg, seed=seed, native_variant='gent_flowmatching', gent_beta='2', gent_nu='inf',
                              **W.config_fields(20000))
    x = torch.randn(64, 30)
    T.seed_everything(seed)
    m = T._build_training_model('rectified_flow', cfg, x, torch.zeros(30), 1.0, torch.device('cuda'), None)
    torch.manual_seed(seed)
    ref = PointResidualCore(30, 512).cuda()
    a, b, s = m.core.state_dict(), ref.state_dict(), m.score_core.state_dict()
    out[seed] = dict(core_equal=all(torch.equal(a[k], b[k]) for k in b), score_copy=all(torch.equal(a[k], s[k]) for k in a))
print(json.dumps(out))
