"""Shared helpers: load a grid checkpoint on CPU and compute the full 30 x 30 Jacobian of the protocol denoiser.

Denoiser (frozen worktree, models.native_gent.NativeGenTFlow.canonical_posterior; normalised units):
    q(y, lambda) = t y + (1 - t) v(t y, 999 t),   t = 1 / (1 + lambda) in float32,
v = velocity core (head 1; the kernel-score core is not used by the Response).  Response = tr d q / d y.
This file only reads checkpoints; it never writes into the grid or the worktree.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
import numpy as np
import torch

CODE = Path('/home/coder/project/lid-repo/worktrees/lid-gent-flow-20261120')
GRID = Path(__file__).resolve().parents[1]/'gent_grid_winner'
sys.path.insert(0, str(CODE)); sys.path.insert(0, str(GRID))
from models import training                       # noqa: E402
from models.native_gent import unit_variance_scale  # noqa: E402

TASK_DIR = {'spiral': 'e1__e1_spiral_pca__coefficients', 'uniform': 'e2__e2_uniform_pca__coefficients',
            'exp': 'e6__e6_exp_pca__coefficients', 'crescent': 'e7__e7_crescent_moon_radius3.0__coefficients',
            'gaussian4': 'e8__e8_gaussian4_pca__coefficients', 'spaghetti': 'e8__e8_spaghetti_pca__coefficients',
            'sphere4': 'e8__e8_sphere4_pca__coefficients'}
D = 30


def load(src, seed, task):
    res = training.load_checkpoint(GRID/'runs'/src/f'seed{seed}'/TASK_DIR[task]/'model.pt', device='cpu')
    m = res.model.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m, np.asarray(res.normalization_mean, dtype=np.float64).reshape(-1), float(res.normalization_scale)


def points(task):
    """256 trace points (raw coefficients) = test rows 0..255."""
    ref = np.load(GRID/'ref/trace_reference.npz')
    return np.asarray(ref[f'{TASK_DIR[task]}__x'], dtype=np.float64)


def tval(lam):
    lam32 = torch.as_tensor([float(lam)], dtype=torch.float32)
    t = 1/(1+lam32)
    return t, 999*t


def q_fn(model, lam):
    t, c = tval(lam)
    def q(y):                                       # y (30,) float32
        yy = y[None]
        return (t*yy+(1-t)*model(t*yy, c))[0]
    return q


def v_fn(model, lam):
    t, c = tval(lam)
    def v(u):
        return model(u[None], c)[0]
    return v


def jac_q(model, y, lam, chunk=256):
    """Jacobian d q / d y, (n, 30, 30) float64, y (n, 30) normalised units."""
    f = torch.func.vmap(torch.func.jacrev(q_fn(model, lam)))
    out = []
    yt = torch.as_tensor(y, dtype=torch.float32)
    for i in range(0, len(yt), chunk):
        out.append(f(yt[i:i+chunk]).double().numpy())
    return np.concatenate(out)


@torch.no_grad()
def q_val(model, y, lam):
    t, c = tval(lam)
    yt = torch.as_tensor(y, dtype=torch.float32)
    return (t*yt+(1-t)*model(t*yt, c.expand(len(yt)))).double().numpy()


@torch.no_grad()
def v_val(model, u, lam):
    t, c = tval(lam)
    ut = torch.as_tensor(u, dtype=torch.float32)
    return model(ut, c.expand(len(ut))).double().numpy()


def kernel_noise(beta, nu, n, seed, dim=D):
    """n draws of the unit-coordinate-variance radial generalized-t noise in R^dim (numpy, float64)."""
    rng = np.random.default_rng(seed)
    g = rng.standard_normal((n, dim))
    u = g/np.linalg.norm(g, axis=1, keepdims=True)
    b, v = float(beta), float(nu)
    g1 = rng.gamma(dim/b, size=n)
    if np.isinf(v):
        r = (b*g1)**(1/b)
    else:
        r = (v*g1/rng.gamma(v/b, size=n))**(1/b)
    return u*(unit_variance_scale(dim, b, v)*r)[:, None]
