"""Why is the new score part worse than the Gaussian one at t = 0.2 ... 0.9 for nu = inf, beta > 2 (G1)?

Random variables: X = val image k (k = 0..n-1, real images, not prior draws); Z ~ the cell's law (safe_gent_noise), one draw
per image and t; u = X + lam Z. For each image, s_method = E[psi(Z) | u] under the pixel prior by
  gauss  : (u - m_gauss)/lam                    (current, tau = 1)
  mf     : tau* (u - m_tau*)/lam                (new, mean-field)
  exact  : importance sampling under the pixel prior (test_posterior.is_exact)
  oracle : kappa(|Z|^2) (u - m_tau)/lam with tau = kappa(|Z|^2) from the true noise radius
L_s(method) = mean over images and coordinates of (s_method - psi(Z))^2; also tau* / kappa(|Z|^2) - 1 (radius error).

  python -u -B diag_score_ninf.py 8 inf  -> diag_score_b8_ninf.json
"""
import json
import sys

import numpy as np
import torch

import common as C
import gent_posterior as GP
import test_posterior as TP
from test_posterior import safe_gent_noise, kernel_score


def main():
    b, n = sys.argv[1], sys.argv[2]
    nimg = int(sys.argv[3]) if len(sys.argv) > 3 else 48
    data = C.datasets('cuda')
    prior = TP.as64(TP.fitted_prior(data))
    fam = GP.Family(b, n)
    val = data['val'].reshape(len(data['val']), -1).double()
    gen = torch.Generator(device='cuda'); gen.manual_seed(11)
    out = []
    for t in (0.9, 0.7, 0.5, 0.3, 0.2, 0.1):
        lam = (1-t)/t
        acc = {k: 0. for k in ('gauss', 'mf', 'exact', 'oracle')}
        rel_mf, rel_ex = [], []
        for k in range(nimg):
            X = val[k]
            Z = safe_gent_noise(torch.randn((1, 3072), device='cuda', dtype=torch.float64, generator=gen),
                                fam.beta, fam.nu, gen)[0]
            psi = kernel_score(Z[None], fam.beta, fam.nu)[0]
            u = X+lam*Z
            m_g, s_g = TP.gauss64(prior, u, lam)
            m_mf, s_mf, tau = TP.mf64(prior, fam, u, lam)
            occ, _, _, _ = TP.pixel_tilt(prior, u, torch.tensor(lam**2/tau, dtype=u.dtype, device='cuda'))
            m_ex, s_ex, _, _, ess = TP.is_exact(prior, fam, u, lam, tau, float((occ > 1e-3).sum()), 2**16, gen)
            kt = float(fam.kappa(Z.square().sum()[None])[0])
            m_o, _ = C.pixel_posterior(prior, u[None], torch.tensor([[lam/kt**.5]], dtype=u.dtype, device='cuda'))
            s_o = kt*(u-m_o[0])/lam
            for name, s in (('gauss', s_g), ('mf', s_mf), ('exact', s_ex), ('oracle', s_o)):
                acc[name] += float((s-psi).square().mean())/nimg
            # implied radius factor of the exact posterior: least-squares fit of s_ex = c (u - m_ex)/lam
            e = (u-m_ex)/lam
            rel_mf.append(tau/kt-1); rel_ex.append(float((s_ex*e).sum()/(e*e).sum())/kt-1)
        r = dict(t=t, lam=lam, L_s=acc, tau_over_true_kappa_minus_1=dict(
            mf_mean=float(np.mean(rel_mf)), mf_rms=float(np.sqrt(np.mean(np.square(rel_mf)))),
            exact_mean=float(np.mean(rel_ex)), exact_rms=float(np.sqrt(np.mean(np.square(rel_ex))))))
        out.append(r)
        print(json.dumps(r), flush=True)
    (C.HERE/f'diag_score_{fam.name}.json').write_text(json.dumps(dict(cell=fam.name, n_images=nimg, rows=out), indent=1))


if __name__ == '__main__':
    main()
