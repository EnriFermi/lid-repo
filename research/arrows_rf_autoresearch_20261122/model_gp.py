"""Two-head model with the analytic part of gent_posterior.py (posterior under the pixel prior for the cell's noise law).

arch keys: as common.TwoHead, plus
  precond = 'pixel_gent' : v = m - (u - m)/lam + g F(y/s, t),   s_head = s_hat + t tau g F'(y/s, t)
                           (m, s_hat, g, tau from gent_posterior.analytic; u = y/t, lam = (1-t)/t, s = sqrt(t^2+(1-t)^2))
            False        : v = F(y, t), s_head = F'(y, t)  (no analytic part)
  src = [beta, nu]       : the cell's noise law (needed by 'pixel_gent').
For beta = 2, nu = inf, 'pixel_gent' equals common.Head(precond='pixel') bit for bit (g0.json).

  python -u -B model_gp.py train --name <run> --cell 8:inf --precond pixel_gent [train.py flags]
"""
from __future__ import annotations

import json
import sys

import torch
from torch import nn

import common as C
import gent_posterior as GP


class HeadGP(nn.Module):
    def __init__(self, core, kind, precond, prior_ref, fam):
        super().__init__()
        self.core, self.kind, self.precond, self.prior_ref, self.fam = core, kind, precond, prior_ref, fam

    def parts(self, y, t):
        n = len(y)
        tt = t.float()[:, None, None, None]
        lam = ((1-tt)/tt).clamp_min(1e-4)
        u = y.float()/tt
        m, sh, gate, tau = GP.analytic(self.prior_ref[0], self.fam, u.reshape(n, -1), lam.reshape(n, 1))
        return u, lam, m.view_as(u), sh.view_as(u), gate.view_as(u), tau.view(n, 1, 1, 1)

    def combine(self, y, t, parts):
        tt = t.float()[:, None, None, None]
        s = (tt.square()+(1-tt).square()).sqrt()
        f = self.core(y/s, t).float()
        u, lam, m, sh, gate, tau = parts
        if self.kind == 'v':
            return m-(u-m)/lam+gate*f
        return sh+tt*tau*gate*f

    def forward(self, y, t):
        if not self.precond:
            return self.core(y, t).float()
        return self.combine(y, t, self.parts(y, t))


class TwoHeadGP(nn.Module):
    def __init__(self, arch):
        super().__init__()
        self.arch = dict(arch)
        a = dict(arch); a.pop('kind'); precond = a.pop('precond', False); beta, nu = a.pop('src')
        self.fam = GP.Family(beta, nu)
        mk = lambda: C.UNet(**a)  # noqa: E731
        ref = None
        if precond:
            assert precond == 'pixel_gent', precond
            C.frozen_path()
            from models.pixel_mixture import PixelMixturePrior
            self.prior = PixelMixturePrior(3*32*32)
            ref = [self.prior]
        self.precond = precond
        self.v = HeadGP(mk(), 'v', precond, ref, self.fam)
        self.s = HeadGP(mk(), 's', precond, ref, self.fam)

    def fit_prior(self, fit):
        if hasattr(self, 'prior'):
            C.TwoHead.fit_prior(self, fit)

    def forward(self, y, t):                    # training: one analytic solve shared by both heads
        if not self.precond:
            return self.v(y, t), self.s(y, t)
        p = self.v.parts(y, t)
        return self.v.combine(y, t, p), self.s.combine(y, t, p)


def build(arch, seed=0):
    torch.manual_seed(seed)
    return TwoHeadGP(arch) if 'src' in arch else C.TwoHead(arch)


def patch():
    C.build = build


if __name__ == '__main__':
    patch()
    import train as TR
    if sys.argv[1] == 'train':
        argv = sys.argv[2:]
        cell = argv[argv.index('--cell')+1]; precond = argv[argv.index('--precond')+1]
        b, n = cell.split(':')
        arch = {'kind': 'unet', 'ch': 32, 'nres': 1, 'norm': 'rms', 'film': True, 'cond': 'loglam',
                'precond': False if precond == 'none' else precond, 'src': [b, n]}
        if precond == 'pixel':
            arch.pop('src')
        i = argv.index('--cell'); del argv[i:i+2]
        i = argv.index('--precond'); del argv[i:i+2]
        sys.argv = [sys.argv[0], '--arch', json.dumps(arch), '--beta', b, '--nu', n]+argv
        TR.main()
