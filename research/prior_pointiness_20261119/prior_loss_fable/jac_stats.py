"""Clean-point Jacobian statistics of every trained model of the winner beta x nu grid (24 smooth cells x 3 seeds x 7 tasks).

x = one of the 256 trace points (ref/trace_reference.npz, raw; normalised with the checkpoint mean and scale), lambda = one of the 29 protocol scales.
J = d q_theta(x, lambda) / d x, q_theta = model.canonical_posterior (30 x 30, torch.func.jacfwd, float32, TF32 off).
Stored per (x, lambda): p1 = tr J, p2 = tr J^2, p3 = tr J^3, fro = |J|_F^2, dfc = |J - J^2|_F^2, asym = |J - J^T|_F^2,
nhalf = #{eigenvalues of J with real part > 1/2}.  Gate: p1 vs test_scale_curves common_response[:256].
  python -B jac_stats.py [--device cuda]  -> jac_stats/<src>__seed<s>__<task>.npz
"""
import argparse, sys
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
G = HERE.parent/'gent_grid_winner'
CODE = Path('/home/coder/project/lid-repo/worktrees/lid-gent-flow-20261120')
sys.path.insert(0, str(CODE)); sys.path.insert(0, str(G))
from models import training   # noqa
from at_selected_common import TASKS, TASK_DIR, NUS, BETAS   # noqa

torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False


def main():
    p = argparse.ArgumentParser(); p.add_argument('--device', default='cuda'); p.add_argument('--limit', type=int, default=0); p.add_argument('--task', default='')
    a = p.parse_args(); dev = a.device
    ref = np.load(G/'ref/trace_reference.npz')
    out = HERE/'jac_stats'; out.mkdir(exist_ok=True)
    n = 0
    for task, _ in TASKS:
        if a.task and task != a.task:
            continue
        xraw = np.asarray(ref[f'{TASK_DIR[task]}__x'], dtype=np.float64)
        for b in BETAS:
            for nu in NUS:
                for s in (0, 1, 2):
                    src = f'b{b}_n{nu}'
                    f = out/f'{src}__seed{s}__{task}.npz'
                    if f.exists():
                        continue
                    run = G/'runs'/src/f'seed{s}'/TASK_DIR[task]
                    c = np.load(run/'test_scale_curves.npz')
                    lam = c['common_scales']
                    res = training.load_checkpoint(run/'model.pt', device=dev)
                    model = res.model.eval()
                    mean = np.asarray(res.normalization_mean, dtype=np.float64).reshape(1, -1)
                    x = torch.as_tensor((xraw-mean)/float(res.normalization_scale), dtype=torch.float32, device=dev)
                    for q in model.parameters():
                        q.requires_grad_(False)
                    st = {k: np.zeros((len(x), len(lam))) for k in ('p1', 'p2', 'p3', 'fro', 'dfc', 'asym', 'nhalf')}
                    for k, l in enumerate(lam):
                        fn = lambda xi: model.canonical_posterior(xi[None], float(l))[0]
                        J = torch.func.vmap(torch.func.jacfwd(fn))(x).double()
                        J2 = J@J
                        st['p1'][:, k] = torch.einsum('nii->n', J).cpu()
                        st['p2'][:, k] = torch.einsum('nii->n', J2).cpu()
                        st['p3'][:, k] = torch.einsum('nij,nji->n', J2, J).cpu()
                        st['fro'][:, k] = J.square().sum((1, 2)).cpu()
                        st['dfc'][:, k] = (J-J2).square().sum((1, 2)).cpu()
                        st['asym'][:, k] = (J-J.transpose(1, 2)).square().sum((1, 2)).cpu()
                        ok = torch.isfinite(J).all((1, 2))
                        ev = np.linalg.eigvals(torch.where(ok[:, None, None], J, torch.zeros_like(J)).cpu().numpy())
                        st['nhalf'][:, k] = (ev.real > 0.5).sum(1)
                    gate = float(np.nanmax(np.abs(st['p1']-c['common_response'][:256])/(1+np.abs(st['p1']))))
                    np.savez_compressed(f, lam=lam, gate=gate, **{k: v.astype(np.float32) for k, v in st.items()})
                    n += 1
                    if n % 20 == 1:
                        print(n, f.name, 'gate rel', gate, flush=True)
                    del model
                    if a.limit and n >= a.limit:
                        return


if __name__ == '__main__':
    main()
