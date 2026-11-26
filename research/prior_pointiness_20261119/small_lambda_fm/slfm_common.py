"""Shared pieces of the small-lambda denoiser study on the spiral (2026-11-21).

Data: cell e1/e1_spiral_pca/coefficients (D = 30). The LID-Benchmarks generator (lid_benchmarks/generators/utils/
pca.py: spiral_pca) draws s ~ U[1, 100] and stores coefficients (sin(s^2)/s, cos(s^2)/s, 0, ..., 0); the cell's
features ARE these coefficients (no PCA rotation is applied to the 'coefficients' representation). The protocol
normalization (mean vector, scalar scale) is the one stored in the pilot / winner checkpoints.

Model: q(y, lambda) = y + F(y, c), F = PointResidualCore(30, 512) (unmodified, from models/), condition
c = 999 (ln lambda - ln 1e-5) / (0 - ln 1e-5). A small MLP u(ln lambda) (EDM2 learned uncertainty) is trained
jointly and not used at inference.

Readout: one function for a generic q(y, lambda) in float64: Response = tr dq/dy (exact, torch.func.jacrev),
Full = Response + ||q - y||^2 / lambda^2 (models/native_tasks.py predict, normalized units).
"""
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO))
from models.point_residual_field import PointResidualCore  # noqa: E402

D = 30
LAM_MIN, LAM_MAX = 1e-5, 1.0
LOG_MIN, LOG_MAX = math.log(LAM_MIN), math.log(LAM_MAX)
DATA = REPO/'data/lid_benchmarks_exact/benchmarks/e1_spiral_pca'
PILOT0 = REPO/'paper/notes/prior_pointiness_20261119/seed_pilot/runs/rectified_flow/seed0/e1__e1_spiral_pca__coefficients'
WINNER_RUNS = REPO/'paper/notes/spiral_autoresearch_20261120/runs'
WINNER_CURVES = REPO/'paper/notes/spiral_autoresearch_20261120/results/lid_curves'
BIN_EDGES = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]


def normalization():
    """(mean (30,) float64, scale float) of the protocol, from the fit_ids.npz written by
    slfm_common's caller (common.load_cell); asserted equal to the winner checkpoint's stored normalization."""
    with np.load(HERE/'fit_ids.npz') as z:
        mean, scale = np.asarray(z['mean'], dtype=np.float64), float(z['scale'])
    ck = torch.load(WINNER_RUNS/'f_b4096_lr3e-4_s0'/'model.pt', map_location='cpu', weights_only=False)
    assert np.array_equal(np.asarray(ck['normalization']['mean'], dtype=np.float64), mean)
    assert float(ck['normalization']['scale']) == scale
    assert np.all(mean[2:] == 0)
    return mean, scale


def stored_coefficients(split):
    return np.load(DATA/split/'coefficients.npy').astype(np.float64)


def fit_points():
    """Stored protocol fit set (99000, 30), normalized, float64."""
    mean, scale = normalization()
    with np.load(HERE/'fit_ids.npz') as z:
        ids = np.asarray(z['fit_ids'])
    return (stored_coefficients('train')[ids] - mean)/scale


def test_points():
    """The 1000 protocol test points in the order of the pilot seed-0 test_predictions.npz query_ids."""
    mean, scale = normalization()
    with np.load(PILOT0/'test_predictions.npz') as z:
        qids = np.asarray(z['query_ids'])
    return (stored_coefficients('test')[qids] - mean)/scale, qids


class SpiralSampler:
    """Fresh spiral points on the GPU in float64, normalized exactly like the stored fit set."""

    def __init__(self, device='cuda'):
        mean, scale = normalization()
        self.m0, self.m1, self.scale = float(mean[0]), float(mean[1]), scale
        self.device = device

    def curve(self, s):
        """s float64 tensor -> (n, 30) float64 normalized points (generator formula: r = 1/s, angle = (1/r) s)."""
        r = 1/s
        ang = (1/r)*s
        x = torch.zeros(len(s), D, dtype=torch.float64, device=s.device)
        x[:, 0] = (r*torch.sin(ang) - self.m0)/self.scale
        x[:, 1] = (r*torch.cos(ang) - self.m1)/self.scale
        return x

    def sample(self, n, generator=None):
        s = 1 + 99*torch.rand(n, dtype=torch.float64, device=self.device, generator=generator)
        return self.curve(s)


def condition_from_loglam(loglam):
    return 999*(loglam - LOG_MIN)/(LOG_MAX - LOG_MIN)


class LogVarNet(nn.Module):
    """EDM2-style learned uncertainty u(ln lambda): Fourier features of nu = normalized ln lambda in [0, 1]
    -> one hidden layer -> scalar (zero-initialised output, so u = 0 at init)."""

    def __init__(self, nfreq=16, hidden=64):
        super().__init__()
        self.register_buffer('freq', math.pi*torch.arange(1, nfreq + 1, dtype=torch.float32))
        self.l1 = nn.Linear(2*nfreq + 1, hidden)
        self.l2 = nn.Linear(hidden, 1)
        nn.init.zeros_(self.l2.weight); nn.init.zeros_(self.l2.bias)

    def forward(self, nu):
        a = nu[:, None]*self.freq
        h = torch.cat((nu[:, None], a.sin(), a.cos()), 1)
        return self.l2(nn.functional.silu(self.l1(h))).squeeze(1)


class SmallLambdaDenoiser(nn.Module):
    """q(y, lambda) = y + core(y, c(lambda)); u is the EDM2 weighting net (training only)."""

    def __init__(self):
        super().__init__()
        self.core = PointResidualCore(D, 512)
        self.u = LogVarNet()

    def q(self, y, lam):
        lam = torch.as_tensor(lam, dtype=y.dtype, device=y.device).expand(len(y))
        return y + self.core(y, condition_from_loglam(lam.log()))


def load_new_model(path, device='cuda', dtype=torch.float64):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    m = SmallLambdaDenoiser()
    m.load_state_dict(ck['ema_state'])
    return m.to(device=device, dtype=dtype).eval()


def load_winner_core(run, device='cuda', dtype=torch.float64):
    """Winner runs used train.py's Core with default options = PointResidualCore math (same Block, mod 0.1);
    only the frequency buffer is named 'freq' there."""
    ck = torch.load(WINNER_RUNS/run/'model.pt', map_location='cpu', weights_only=False)
    a = ck['args']
    assert a['arch'] == 'custom' and a['width'] == 512 and a['blocks'] == 4 and a['cond'] == 128 and \
        a['mult'] == 1 and a['mod_scale'] == 0.1 and a['time_feature'] == '999t' and a['in_scale'] == 'none' and \
        not a['out_norm'] and not a['film_skip']
    st = {('condition_frequencies' if k == 'freq' else k): v for k, v in ck['ema_state'].items()}
    core = PointResidualCore(D, 512)
    core.load_state_dict(st, strict=True)
    return core.to(device=device, dtype=dtype).eval()


def q_new(model):
    return lambda y, lam: model.q(y, lam)


def q_winner(core):
    """Protocol rectified-flow posterior mean: t = 1/(1+lambda) (in the dtype of y, float64 at readout),
    q = t y + (1 - t) v(t y, 999 t)."""
    def q(y, lam):
        lam = torch.as_tensor(lam, dtype=y.dtype, device=y.device).expand(len(y))
        t = 1/(1 + lam)
        return t[:, None]*y + (1 - t)[:, None]*core(t[:, None]*y, 999*t)
    return q


def readout(qfn, y, lam, chunk=250):
    """Exact Response = tr dq/dy and Full = Response + ||q - y||^2 / lambda^2 per point (float64 in, out)."""
    resp, full = [], []
    for a in range(0, len(y), chunk):
        yy = y[a:a+chunk]
        f = lambda v: qfn(v, lam).sum(0)  # rows are independent, so d f_i / d y_b,j = d q_b,i / d y_b,j
        J = torch.func.jacrev(f)(yy)  # (D_out, n, D_in)
        tr = torch.einsum('ini->n', J)
        with torch.no_grad():
            qq = qfn(yy, lam)
        resp.append(tr.detach())
        full.append((tr + ((qq - yy)/lam).square().sum(1)).detach())
    return torch.cat(resp), torch.cat(full)


def lambda_grid():
    return np.asarray(json.load(open(HERE/'lambda_grid.json'))['lam'], dtype=np.float64)
