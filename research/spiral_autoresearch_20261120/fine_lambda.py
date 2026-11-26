"""Full LID (mean over the first 300 test points) on a fine lambda grid 4..30 (33 points), to see whether a bump in the
29-point curve is a single-lambda glitch or a smooth structure in t. Same readout as the protocol (native_tasks.predict,
exact trace). Args: run names of train.py runs, or pilot_final<s>.

  cd /home/coder/project/lid-repo && PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=0 \
    .venv/bin/python -B paper/notes/spiral_autoresearch_20261120/fine_lambda.py f_b4096_s0 ... | tee results/fine_lambda.txt
"""
import sys, argparse, numpy as np, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common, train as tr
from experiments.fair_campaign import inventory, dataset_spec
from datasets.registry import load_split
from models import training
from models.native_tasks import predict
torch.backends.cuda.matmul.allow_tf32 = False
cfg, cells = inventory(); cell = next(c for c in cells if c.key == common.CELL)
test = load_split(common.DATA, dataset_spec(cell), 'test', representation=cell.representation, mmap_mode='r')
q = np.asarray(test.features).reshape(len(test.features), -1)[:300]
res = training.load_checkpoint(common.pilot_dir(0)/'model.pt', device='cuda')
lams = np.geomspace(4, 30, 33)
for name in sys.argv[1:]:
    if name.startswith('pilot'):
        r = training.load_checkpoint(common.pilot_dir(int(name[-1]))/'model.pt', device='cuda'); r.model.load_state_dict(r.final_model_state); m = r.model
    else:
        ck = torch.load(tr.RUNS/name/'model.pt', map_location='cpu', weights_only=False)
        core = tr.build(argparse.Namespace(**ck['args']), 30).cuda().eval(); core.load_state_dict(ck['ema_state'])
        res.model.core = core; m = res.model
    vals = [predict(m, q, float(l), res.normalization_mean, res.normalization_scale, 'full', 'exact', 0, 0, 300).mean() for l in lams]
    print(f'{name:16s}', ' '.join(f'{v:5.2f}' for v in vals), flush=True)
print('t       ', ' '.join(f'{1/(1+l):5.3f}' for l in lams))
