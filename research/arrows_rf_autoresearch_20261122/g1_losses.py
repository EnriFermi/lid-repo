"""Gate G1: held-out loss of the analytic part alone (U-Net correction F = 0) for every source of the grid.

Random variables: X = one of val[:2000] (selection images); Z ~ the cell's noise law (safe_gent_noise, fixed seed as in
common.heldout_loss); t = each of the 9 loss times, plus t ~ U[0.001, 1] (8 draws per image) for the uniform column.
L_v(t) = mean over images and coordinates of (v_a(Y_t, t) - (X - Z))^2, L_s(t) = same with (s_a - psi(Z))^2 (no L_s for the
ball). current = Gaussian per-pixel formula used by the stopped grid (common.Head precond='pixel', F = 0);
new = gent_posterior.analytic (posterior under the same pixel prior for that cell's noise law).

  python -u -B g1_losses.py   -> g1.json
"""
import json
import time

import numpy as np
import torch

import common as C
import gent_posterior as GP
import test_posterior as TP


class Analytic(torch.nn.Module):
    def __init__(self, prior, fam, new):
        super().__init__()
        self.prior, self.fam, self.new = prior, fam, new

    def _parts(self, y, t):
        n = len(y)
        tt = t.float()[:, None]
        lam = ((1-tt)/tt).clamp_min(1e-4)
        u = y.reshape(n, -1).float()/tt
        if self.new:
            m, s, gate, tau = GP.analytic(self.prior, self.fam, u, lam)
        else:
            m, gate = C.pixel_posterior(self.prior, u, lam)
            s = (u-m)/lam
        return (m-(u-m)/lam).view_as(y), s.view_as(y)

    def v(self, y, t):
        return self._parts(y, t)[0]

    def s(self, y, t):
        return self._parts(y, t)[1]


def main():
    data = C.datasets('cuda')
    prior = TP.fitted_prior(data)
    cells = [(b, n) for b in ('2', '3', '4', '8') for n in ('2.5', '3', '5', '10', '30', 'inf')]+[('inf', 'inf')]
    rows = []
    t0 = time.time()
    for b, n in cells:
        fam = GP.Family(b, n)
        r = dict(cell=fam.name, t=C.LOSS_T.tolist())
        for tag, new in (('current', False), ('new', True)):
            r[tag] = C.heldout_loss(Analytic(prior, fam, new), data['val'], ball=fam.ball, beta=b, nu=n)
        rows.append(r)
        cv, nv = np.array(r['current']['v']), np.array(r['new']['v'])
        cs, ns = np.array(r['current']['s']), np.array(r['new']['s'])
        print(fam.name, 'Lv uniform %.4f -> %.4f' % (r['current']['v_uniform'], r['new']['v_uniform']),
              'Ls uniform %.4f -> %.4f' % (r['current']['s_uniform'], r['new']['s_uniform']),
              'max rel increase v %.2e s %.2e' % (float(np.max((nv-cv)/cv)),
                                                  0.0 if fam.ball else float(np.max((ns-cs)/cs))),
              f'{time.time()-t0:.0f}s', flush=True)
        (C.HERE/'g1.json').write_text(json.dumps(rows, indent=1))


if __name__ == '__main__':
    main()
