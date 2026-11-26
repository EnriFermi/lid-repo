"""Gate G4: the corrected analytic part is differentiable for the JVP readout and its cost.

(1) Derivative check. Model = untrained TwoHeadGP (zero-initialised output conv, so F = 0: analytic part only), float64.
    For val images x (8), lam in (0.11, 1, 9) and one Rademacher direction e: eps.J e from torch.func.jvp of
    q(x) = t x + (1 - t) v(t x, t) vs the central difference (q(x + h e) - q(x - h e)).e / (2h), h = 1e-4.
(2) Readout speed: Response rows/s (JVP, fp32, compiled, 2048 rows per call) for trained-size models, new vs current.
  python -u -B g4_check.py  -> g4.json
"""
import json
import time

import torch
from torch.func import jvp

import common as C
import gent_posterior as GP
import model_gp as MG
import test_posterior as TP


def main():
    data = C.datasets('cuda')
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    x = data['val'][:8].double()
    out = dict(derivative=[], speed=[])
    base = {'kind': 'unet', 'ch': 32, 'nres': 1, 'norm': 'rms', 'film': True, 'cond': 'loglam', 'precond': 'pixel_gent'}
    for b, n in (('2', 'inf'), ('2', '2.5'), ('4', '5'), ('8', 'inf'), ('8', '2.5'), ('inf', 'inf')):
        m = MG.build({**base, 'src': [b, n]}).cuda(); m.fit_prior(data['fit'])
        p64 = TP.as64(m.prior); fam = m.fam
        g = torch.Generator(device='cuda'); g.manual_seed(0)
        e = (torch.randint(0, 2, x.shape, generator=g, device='cuda').double()*2-1)
        for lam in (0.111, 1.0, 9.0):
            def f(z, lam=lam):             # q = t z + (1 - t) v_a(t z, t), v_a = m - (u - m)/lam, u = z (F = 0)
                u = z.reshape(len(z), -1); lt = torch.full((len(z), 1), lam, dtype=z.dtype, device=z.device)
                mm = GP.analytic(p64, fam, u, lt)[0]
                t = 1/(1+lam)
                return (t*u+(1-t)*(mm-(u-mm)/lam)).view_as(z)
            with torch.no_grad():
                _, jv = jvp(f, (x,), (e,))
                h = 1e-4
                fd = ((f(x+h*e)-f(x-h*e))/(2*h)*e).sum((1, 2, 3))
            an = (jv*e).sum((1, 2, 3))
            rel = float(((an-fd).abs()/fd.abs().clamp_min(1e-8)).max())
            out['derivative'].append(dict(cell=m.fam.name, lam=lam, max_rel_err=rel, jvp=an.tolist(), fd=fd.tolist()))
            print(m.fam.name, lam, 'max rel err %.2e' % rel, 'trace-direction mean %.3f' % float(an.mean()), flush=True)
    xs = data["holdout"][:1024]
    for precond, src in (('pixel', None), ('pixel_gent', ['8', 'inf']), ('pixel_gent', ['2', '2.5']), (False, ['8', 'inf'])):
        arch = {**base, 'precond': precond}
        if src:
            arch['src'] = src
        m = MG.build(arch).cuda(); m.fit_prior(data['fit']); m = m.float().eval()
        C.response_only(m, xs[:128], 1.0, 16)
        torch.cuda.synchronize(); t0 = time.time()
        C.response_only(m, xs, 1.0, 16)
        torch.cuda.synchronize()
        r = dict(precond=str(precond), src=src, jvp_rows_per_s=1024*16/(time.time()-t0))
        out['speed'].append(r); print(r, flush=True)
    (C.HERE/'g4.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
