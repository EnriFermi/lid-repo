"""Shared pieces of the Arrows Gaussian rectified-flow study (2026-11-22).

Formulation (fixed, = winner_pack.py / models.native_gent.NativeGenTFlow, Gaussian cell beta=2, nu=inf):
  Y_t = t X + (1 - t) Z,  Z ~ N(0, I_3072),  t = 0.001 + 0.999 u,  u ~ U[0, 1]
  loss = mean_{batch,coord} (v(Y_t, t) - (X - Z))^2 + mean_{batch,coord} (s(Y_t, t) - Z)^2   (psi(Z) = Z)
  readout at query x and per-coordinate noise lambda: t = 1/(1+lambda),
    q = t x + (1-t) v(t x, t),  Response = tr dq/dx,  Full = Response + ((x - q)/lambda) . s(t x, t)
Data: exact uint8 e2_arrows (Tempczyk et al. LIDL generator), v2 source-train split 99000 fit / 1000 holdout
(lid-research-readable/results/arrows_repair_20260910/data), x = (raw - fit mean) / 40.24839401245117 (fit RMS).
Selection images: holdout (lambda selection, protocol) and val[:2000] (recipe comparison). Test: test split, opened
once at the end.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
REPO = Path('/home/coder/project/lid-repo')
FROZEN = REPO/'worktrees/lid-gent-flow-20261120'
DATA = REPO/'data/lid_benchmarks_exact/benchmarks/e2_arrows'
SPLIT = REPO/'worktrees/lid-research-readable/results/arrows_repair_20260910/data'
RMS = 40.24839401245117
TIME_MIN, TIME_MAX, CONDITION = 0.001, 1.0, 999.
N_VAL_SEL = 2000


def frozen_path():
    if str(FROZEN) not in sys.path:
        sys.path.insert(0, str(FROZEN))


def protocol_scales():
    """models.fair_measurements.model_scales for RF with time_min 0.001: geomspace(1/256, 999, 29)."""
    g = np.geomspace(1/256, (1-TIME_MIN)/TIME_MIN, 29)
    g[0], g[-1] = 1/256, (1-TIME_MIN)/TIME_MIN
    return g


# ----------------------------------------------------------------------------- data
def load_split(name):
    raw = np.load(DATA/name/'dataset.npy')
    lid = np.load(DATA/name/'lid.npy')
    return raw, lid


def mean_image():
    return np.load(SPLIT/'mean.npy').astype(np.float32)          # (32, 32, 3), fit mean


def to_model(raw, device='cuda'):
    """uint8 (n, 32, 32, 3) -> normalized float32 NCHW on device."""
    x = (raw.astype(np.float32)-mean_image()[None])/RMS
    return torch.from_numpy(x).permute(0, 3, 1, 2).contiguous().to(device)


def to_raw(x):
    """normalized NCHW tensor -> float raw HWC numpy (not clipped)."""
    return x.permute(0, 2, 3, 1).cpu().numpy()*RMS+mean_image()[None]


def datasets(device='cuda'):
    raw, lid = load_split('train')
    fit = np.load(SPLIT/'fit_indices.npy'); hold = np.load(SPLIT/'holdout_indices.npy')
    vraw, vlid = load_split('val')
    out = dict(fit=to_model(raw[fit], device), holdout=to_model(raw[hold], device), holdout_lid=lid[hold].astype(np.float64),
               val=to_model(vraw[:N_VAL_SEL], device), val_lid=vlid[:N_VAL_SEL].astype(np.float64),
               val_raw=vraw[:N_VAL_SEL], fit_raw_sample=raw[fit[:64]])
    return out


# ----------------------------------------------------------------------------- networks
def sinusoid(c, dim=128, max_period=10000.):
    half = dim//2
    f = torch.exp(-math.log(max_period)*torch.arange(half, device=c.device, dtype=torch.float32)/(half-1))
    a = c.float()[:, None]*f[None]
    return torch.cat((a.sin(), a.cos()), 1)


class FrozenUNet(nn.Module):
    """models.image_gaussian_fields.ImageUNet of the frozen worktree, called as NativeField.raw does for images:
    condition 999 t into its sinusoid (64 frequencies 1 ... 1e-4)."""
    def __init__(self, width=32, cond='999t'):
        super().__init__()
        frozen_path()
        from models.image_gaussian_fields import ImageUNet
        self.net = ImageUNet(3, width)
        self.cond = cond

    def forward(self, x, t):
        if self.cond == 'loglam':        # 4 log((1-t)/t) = 4 log lambda into the same sinusoid
            return self.net(x, 4*torch.log((1-t).clamp_min(1e-6)/t))
        return self.net(x, CONDITION*t)


class PixelRMSNorm(nn.Module):
    """RMS normalization over channels at each pixel (no spatial pooling, so no image-wide coupling in the Jacobian);
    learned per-channel gain."""
    def __init__(self, c, eps=1e-6):
        super().__init__()
        self.g = nn.Parameter(torch.ones(1, c, 1, 1)); self.eps = eps

    def forward(self, x):
        return x*torch.rsqrt(x.float().square().mean(1, keepdim=True)+self.eps).to(x.dtype)*self.g


def make_norm(norm, c):
    if norm is True or norm == 'gn':
        return nn.GroupNorm(math.gcd(32, c), c)
    if norm == 'rms':
        return PixelRMSNorm(c)
    return nn.Identity()


class ResBlock(nn.Module):
    def __init__(self, cin, cout, emb, norm, film, dropout=0.):
        super().__init__()
        self.n1 = make_norm(norm, cin)
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.film = film
        self.e = nn.Linear(emb, 2*cout if film else cout)
        self.n2 = make_norm(norm, cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        nn.init.zeros_(self.c2.weight); nn.init.zeros_(self.c2.bias)
        self.skip = nn.Identity() if cin == cout else nn.Conv2d(cin, cout, 1)

    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x)))
        e = self.e(e)[:, :, None, None]
        if self.film:
            a, b = e.chunk(2, 1)
            h = self.n2(h)*(1+a)+b
        else:
            h = self.n2(h+e)
        h = self.c2(F.silu(h))
        return self.skip(x)+h


class Attn(nn.Module):
    def __init__(self, c, norm):
        super().__init__()
        self.n = make_norm(norm, c)
        self.qkv = nn.Conv2d(c, 3*c, 1); self.o = nn.Conv2d(c, c, 1)
        nn.init.zeros_(self.o.weight); nn.init.zeros_(self.o.bias)
        self.heads = max(1, c//64)

    def forward(self, x):
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.n(x)).reshape(B, 3, self.heads, C//self.heads, H*W).unbind(1)
        h = F.scaled_dot_product_attention(q.transpose(-1, -2), k.transpose(-1, -2), v.transpose(-1, -2))
        return x+self.o(h.transpose(-1, -2).reshape(B, C, H, W))


class UNet(nn.Module):
    """DDPM-style U-Net: levels at 32/16/8, nres blocks per level, optional GroupNorm / FiLM / attention at 8x8.
    cond: '999t' (sinusoid of 999 t, as the frozen core) or 'loglam' (sinusoid of 4 log((1-t)/t), period-matched)."""
    def __init__(self, ch=64, mult=(1, 2, 2), nres=2, norm=True, film=True, attn=False, cond='loglam'):
        super().__init__()
        self.cond = cond
        emb = 4*ch
        self.temb = nn.Sequential(nn.Linear(128, emb), nn.SiLU(), nn.Linear(emb, emb))
        self.inp = nn.Conv2d(3, ch, 3, padding=1)
        self.down = nn.ModuleList(); chans = [ch]; c = ch
        for i, m in enumerate(mult):
            for _ in range(nres):
                self.down.append(ResBlock(c, ch*m, emb, norm, film)); c = ch*m; chans.append(c)
            if i < len(mult)-1:
                self.down.append(nn.AvgPool2d(2)); chans.append(c)
        self.mid1 = ResBlock(c, c, emb, norm, film)
        self.attn = Attn(c, norm) if attn else None
        self.mid2 = ResBlock(c, c, emb, norm, film)
        self.up = nn.ModuleList()
        for i, m in reversed(list(enumerate(mult))):
            for _ in range(nres+1):
                self.up.append(ResBlock(c+chans.pop(), ch*m, emb, norm, film)); c = ch*m
            if i > 0:
                self.up.append(nn.Upsample(scale_factor=2, mode='nearest'))
        self.out_norm = make_norm(norm, c)
        self.out = nn.Conv2d(c, 3, 3, padding=1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, x, t):
        if self.cond == '999t':
            c = CONDITION*t
        else:
            c = 4*torch.log((1-t).clamp_min(1e-6)/t)
        e = self.temb(sinusoid(c))
        h = self.inp(x); hs = [h]
        for m in self.down:
            h = m(h) if isinstance(m, nn.AvgPool2d) else m(h, e)
            hs.append(h)
        h = self.mid1(h, e)
        if self.attn is not None:
            h = self.attn(h)
        h = self.mid2(h, e)
        for m in self.up:
            if isinstance(m, nn.Upsample):
                h = m(h)
            else:
                h = m(torch.cat((h, hs.pop()), 1), e)
        return self.out(F.silu(self.out_norm(h)))


class Head(nn.Module):
    """One head (velocity or score) = core network F plus an optional fixed analytic part (architecture only; the
    head output, its target and the loss are unchanged). s2 = t^2 + (1-t)^2, s = sqrt(s2).
      precond=False   : v = F(y, t)                                   (as the grid / frozen NativeField)
      precond='gauss' : posterior of unit-variance Gaussian data,
                        v = (2t-1)/s2 y + F(y/s, t)/s,   score = (1-t)/s2 y + (t/s) F(y/s, t)
      precond='pixel' : posterior of the fit-only independent-pixel prior (point mass at the raw zero level +
                        one Gaussian per pixel, models.pixel_mixture.PixelMixturePrior), with u = y/t, lam = (1-t)/t,
                        m = E_prior[X | u], g = its gate:  v = m - (u - m)/lam + g F(y/s, t),
                        score = (u - m)/lam + t g F(y/s, t)."""
    def __init__(self, core, kind, precond, prior_ref=None):
        super().__init__()
        self.core, self.kind, self.precond = core, kind, precond
        self.prior_ref = prior_ref

    def forward(self, y, t):
        if not self.precond:
            return self.core(y, t).float()
        tt = t.float()[:, None, None, None]
        s2 = tt.square()+(1-tt).square(); s = s2.sqrt()
        f = self.core(y/s, t).float()
        if self.precond == 'pixel':
            prior = self.prior_ref[0]
            lam = ((1-tt)/tt).clamp_min(1e-4)
            u = y.float()/tt
            n = len(y)
            m, gate = pixel_posterior(prior, u.reshape(n, -1), lam.reshape(n, 1))
            m = m.view_as(u); gate = gate.view_as(u)
            zhat = (u-m)/lam
            if self.kind == 'v':
                return m-zhat+gate*f
            return zhat+tt*gate*f
        if self.kind == 'v':
            return (2*tt-1)/s2*y+f/s
        return (1-tt)/s2*y+tt/s*f


def pixel_posterior(prior, channel, noise_ratio):
    """models.pixel_mixture.PixelMixturePrior.posterior without its host-side `fitted` check (CUDA-graph safe);
    same formula. Returns (mean, gate)."""
    variance = noise_ratio.square()
    total = prior.positive_variance+variance
    odds = (prior.probability.log()-torch.log1p(-prior.probability)+.5*(variance.log()-total.log())
            +(channel-prior.zero).square()/(2*variance)-(channel-prior.positive_mean).square()/(2*total))
    occupied = odds.sigmoid()
    gain = prior.positive_variance/total
    positive = prior.positive_mean+gain*(channel-prior.positive_mean)
    mean = prior.zero+occupied*(positive-prior.zero)
    gate = occupied+(1-occupied)*variance/(1+variance)
    return mean, gate


class TwoHead(nn.Module):
    def __init__(self, arch):
        super().__init__()
        self.arch = dict(arch)
        a = dict(arch); kind = a.pop('kind'); precond = a.pop('precond', False)
        if precond is True:
            precond = 'gauss'
        mk = (lambda: FrozenUNet(**a)) if kind == 'frozen' else (lambda: UNet(**a))
        ref = None
        if precond == 'pixel':
            frozen_path()
            from models.pixel_mixture import PixelMixturePrior
            self.prior = PixelMixturePrior(3*32*32)
            ref = [self.prior]
        self.v = Head(mk(), 'v', precond, ref)
        self.s = Head(mk(), 's', precond, ref)

    def fit_prior(self, fit):
        if hasattr(self, 'prior'):
            zero = ((0-torch.from_numpy(mean_image()).permute(2, 0, 1))/RMS).reshape(-1).to(fit.device, fit.dtype)
            self.prior.fit(fit.reshape(len(fit), -1), zero)

    def forward(self, y, t):
        return self.v(y, t), self.s(y, t)


def build(arch, seed=0):
    torch.manual_seed(seed)
    return TwoHead(arch)


def nparams(m):
    return sum(p.numel() for p in m.parameters())


# ----------------------------------------------------------------------------- readout
def posterior(model, x, lam):
    t = 1/(1+lam)
    tt = t[:, None, None, None]
    return tt*x+(1-tt)*model.v(tt*x, t)


_TRACE_FN = {}


def _trace_fn(model):
    """eps . (J eps) for q = posterior(model, ., lam) by forward-mode JVP, torch.compile'd once per model (fp32)."""
    from torch.func import jvp
    key = id(model)
    if key not in _TRACE_FN:
        def tr(xr, ep, lr):
            _, jv = jvp(lambda z: posterior(model, z, lr), (xr,), (ep,))
            return (jv*ep).sum((1, 2, 3))
        _TRACE_FN.clear()
        _TRACE_FN[key] = torch.compile(tr, dynamic=False) if COMPILE_READOUT else tr
    return _TRACE_FN[key]


COMPILE_READOUT = True
ROWS = 2048                      # JVP rows (images x probes) per call


@torch.no_grad()
def response_only(model, x, lam, probes=16, seed=0, chunk=None):
    """Response = tr dq/dx by Hutchinson with `probes` Rademacher probes (fixed per seed, shared by all images)."""
    g = torch.Generator(device=x.device); g.manual_seed(seed)
    n = len(x)
    R = torch.zeros(n, dtype=torch.float64, device=x.device)
    eps_all = (torch.randint(0, 2, (probes, *x.shape[1:]), generator=g, device=x.device).float()*2-1)
    per = max(1, ROWS//probes)
    fn = _trace_fn(model)
    for a in range(0, n, per):
        xb = x[a:a+per]; b = len(xb)
        if b < per:                                        # pad the last chunk: one compiled shape
            xb = torch.cat((xb, xb[:1].expand(per-b, *xb.shape[1:])))
        xr = xb.repeat_interleave(probes, 0); ep = eps_all.repeat(per, 1, 1, 1)
        lr = torch.full((len(xr),), float(lam), device=x.device)
        R[a:a+b] = fn(xr, ep, lr).double().view(per, probes).mean(1)[:b]
    return R.cpu().numpy()


@torch.no_grad()
def readout(model, x, lam, probes=16, seed=0, chunk=512):
    """Full and Response at one scale for normalized queries (float64 numpy); fp32, caller disables TF32.
    Full = Response + ((x - q)/lam) . s(t x, t)."""
    R = torch.as_tensor(response_only(model, x, lam, probes, seed), device=x.device)
    n = len(x)
    lam_t = torch.full((n,), float(lam), device=x.device, dtype=torch.float32)
    corr = torch.zeros(n, dtype=torch.float64, device=x.device)
    for a in range(0, n, chunk):
        xb = x[a:a+chunk]; lb = lam_t[a:a+chunk]
        t = 1/(1+lb); tt = t[:, None, None, None]
        q = posterior(model, xb, lb)
        s = model.s(tt*xb, t)
        corr[a:a+chunk] = (((xb-q)/float(lam))*s).sum((1, 2, 3)).double()
    return (R+corr).cpu().numpy(), R.cpu().numpy()


def curves_response(model, x, scales, probes=16, seed=0, chunk=256):
    return np.stack([response_only(model, x, lam, probes, seed, chunk) for lam in scales], 1)


def curves(model, x, scales, probes=16, seed=0, chunk=256):
    F_, R_ = [], []
    for lam in scales:
        f, r = readout(model, x, lam, probes, seed, chunk)
        F_.append(f); R_.append(r)
    return np.stack(F_, 1), np.stack(R_, 1)          # (n, L)


def select(curve, target):
    """protocol rule: argmin over scales of mean |pred - target|, ties -> smallest scale."""
    mae = np.abs(curve-target[:, None]).mean(0)
    best = mae.min()
    return int(np.flatnonzero(mae <= best+1e-12)[0]), mae


# ----------------------------------------------------------------------------- held-out loss at matched t
LOSS_T = np.array([0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 0.99])
LOSS_SEED = 20261122


@torch.no_grad()
def heldout_loss(model, x, chunk=500, ball=False, beta='2', nu='inf'):
    """Per head, per fixed t (LOSS_T) and the uniform-t average (32 fixed t draws per image), fixed noise from a CPU
    generator seeded LOSS_SEED. Returns dict(t=list, v=list, s=list, v_uniform, s_uniform)."""
    g = torch.Generator(device='cpu'); g.manual_seed(LOSS_SEED)
    n = len(x)
    b_, n_ = (math.inf if str(beta) == 'inf' else float(beta)), (math.inf if str(nu) == 'inf' else float(nu))
    gauss = b_ == 2 and math.isinf(n_)
    gg = torch.Generator(device=x.device); gg.manual_seed(LOSS_SEED)
    frozen_path()
    from models.native_gent import kernel_score
    sys.path.insert(0, str(REPO/'paper/notes/prior_pointiness_20261119/gent_grid_winner'))
    from safe_noise import safe_gent_noise

    def src(zz):
        if gauss:
            return zz, zz
        nz = safe_gent_noise(zz.reshape(n, -1), b_, n_, gg)
        ps = None if ball else kernel_score(nz, b_, n_).reshape(zz.shape)
        return nz.reshape(zz.shape), ps
    z = torch.randn((n, *x.shape[1:]), generator=g).to(x.device)
    tu = (TIME_MIN+(TIME_MAX-TIME_MIN)*torch.rand((8, n), generator=g)).to(x.device)
    zu = [torch.randn((n, *x.shape[1:]), generator=g).to(x.device) for _ in range(8)]
    z = src(z); zu = [src(q) for q in zu]
    out = dict(t=LOSS_T.tolist(), v=[], s=[], source=[str(beta), str(nu)])

    def one(t, zz):
        lv = ls = 0.
        zz, pp = zz
        for a in range(0, n, chunk):
            xb, zb, tb = x[a:a+chunk], zz[a:a+chunk], t[a:a+chunk]
            pb = None if pp is None else pp[a:a+chunk]
            tt = tb[:, None, None, None]
            y = tt*xb+(1-tt)*zb
            v = model.v(y, tb)
            lv += float((v-(xb-zb)).square().mean((1, 2, 3)).double().sum())
            if not ball:
                s = model.s(y, tb)
                ls += float((s-pb).square().mean((1, 2, 3)).double().sum())
        return lv/n, ls/n
    for tv in LOSS_T:
        lv, ls = one(torch.full((n,), float(tv), device=x.device), z)
        out['v'].append(lv); out['s'].append(ls)
    uv = [one(tu[k], zu[k]) for k in range(8)]
    out['v_uniform'] = float(np.mean([u[0] for u in uv])); out['s_uniform'] = float(np.mean([u[1] for u in uv]))
    return out


# ----------------------------------------------------------------------------- sampling
@torch.no_grad()
def sample(model, n, steps=200, seed=0, device='cuda', solver='heun'):
    """ODE dY/dt = v(Y, t) from Y = Z at t = TIME_MIN... (Y_0 = Z) to t = 1, uniform grid; returns normalized NCHW."""
    g = torch.Generator(device=device); g.manual_seed(seed)
    y = torch.randn((n, 3, 32, 32), generator=g, device=device)
    ts = torch.linspace(0., 1., steps+1, device=device)
    for i in range(steps):
        t0, t1 = ts[i].clamp(min=TIME_MIN), ts[i+1]
        h = float(t1-ts[i])
        v0 = model.v(y, t0.expand(n))
        if solver == 'heun' and i < steps-1:
            y1 = y+h*v0
            v1 = model.v(y1, t1.expand(n))
            y = y+h*0.5*(v0+v1)
        else:
            y = y+h*v0
    return y


def count_arrows(raw_hwc, thr=60):
    """Connected components (8-neighbour) of pixels with max channel > thr; overlapping arrows merge, so the counter
    under-counts; it is applied identically to real and generated images."""
    from scipy import ndimage
    img = np.clip(raw_hwc, 0, 255)
    mask = img.max(-1) > thr
    st = np.ones((3, 3))
    return np.array([ndimage.label(m, structure=st)[1] for m in mask])
