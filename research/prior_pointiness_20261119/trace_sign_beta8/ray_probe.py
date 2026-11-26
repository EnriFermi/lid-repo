"""Test (c) on gaussian4: the learned normal block along normal rays, from the clean point out through the training shell.

gaussian4 data lie in the coordinate plane A = R^5 (normalised units; X_perp = 0 exactly), so for every kernel and every
y, lambda:  E[X_perp | Y = y] = 0  and the exact normal block of d q / d y is 0.  The velocity target in the normal
coordinates is deterministic: v*_perp(u, t) = -u_perp / (1 - t)  (u = t y = network input).

Random variables: x = one of the first NX trace points (test rows; weight 1/NX); e = unit vector uniform on the unit sphere
of the 25-dim normal space (NE independent draws per point, numpy seed 7); lambda = one of the first 4 protocol scales.
Ray: y(r) = x + lambda r e, r >= 0 in units of lambda (training inputs at scale lambda have |y_perp| = lambda |Z_perp|,
Z ~ the model's kernel, so the shell sits at r ~ |Z_perp|).
Per (x, e, r): J = d q / d y (jaclib.jac_q),
  c_rad(r) = e^T J e                                       (radial diagonal element; exact 0)
  c_ang(r) = (sum_{i perp} J_ii - c_rad) / 24               (mean angular diagonal element; exact 0)
  T_off(r) = sum_{i perp} J_ii = c_rad + 24 c_ang            (normal-block trace; exact 0; T_off(0) = the clean readout's
                                                              normal block)
  m(r)     = e . q(y(r)) / lambda                           (normal displacement of the denoiser in units of lambda; exact 0)
Elasticities of the learned normal speed g = -e . v(u) at u = t y(r) on the shell (r = median |Z_perp|):
  eps_r  = d log g / d log r at fixed condition  (exact +1)
  eps_t  = d log g / d log lambda' at fixed input u, condition 999 t(lambda')  (exact -(1/(1+lambda)) ~ -1)
  (finite differences r e^{+-0.05}, lambda e^{+-0.05}; along the band r ~ lambda both targets add to ~0)
Density of the shell: histogram of |Z_perp| over 2e5 draws of the model's kernel (numpy seed 11).

  python -B ray_probe.py  -> ray_probe.npz, ray_probe.json
"""
import json
import time
from pathlib import Path

import numpy as np
import torch

import jaclib as J

HERE = Path(__file__).resolve().parent
SRCS = ['b8_ninf', 'b8_n30', 'b8_n10', 'b8_n5', 'b8_n2.5', 'b2_ninf', 'b2_n5', 'b2_n2.5', 'b4_ninf', 'b3_ninf']
R = np.array([0, 0.25, 0.5, 0.75, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 8, 9, 10, 12, 15])
NX, NE, NLAM = 64, 4, 4
TASK = 'gaussian4'


def unit_normals(n, seed):
    rng = np.random.default_rng(seed)
    g = rng.standard_normal((n, 25))
    return g/np.linalg.norm(g, axis=1, keepdims=True)


def main():
    torch.set_num_threads(16)
    x = J.points(TASK)[:NX]
    E = unit_normals(NX*NE, 7)
    out, summ = {}, {}
    t0 = time.time()
    for src in SRCS:
        b, n = src[1:].split('_n')
        zp = np.linalg.norm(J.kernel_noise(b, n, 200000, 11)[:, 5:], axis=1)
        rmed = float(np.median(zp))
        hist, edges = np.histogram(zp, bins=np.linspace(0, 15, 61), density=True)
        out[f'{src}__hist'] = hist; out['hist_edges'] = edges
        for s in range(3):
            m, mean, scale = J.load(src, s, TASK)
            y0 = (x-mean)/scale
            lam_all = np.load(J.GRID/'runs'/src/f'seed{s}'/J.TASK_DIR[TASK]/'test_scale_curves.npz')['common_scales']
            res = np.zeros((NLAM, 4, len(R)))            # c_rad, c_ang, T_off, m  (means over x, e)
            res_sd = np.zeros((NLAM, 4, len(R)))
            el = np.zeros((NLAM, 2))
            for k in range(NLAM):
                lam = float(lam_all[k])
                xe = np.repeat(y0, NE, 0)                 # (NX NE, 30)
                e30 = np.zeros_like(xe); e30[:, 5:] = E
                Y = (xe[None]+lam*R[:, None, None]*e30[None]).reshape(-1, 30)
                Jq = J.jac_q(m, Y, lam, chunk=1024).reshape(len(R), NX*NE, 30, 30)
                crad = np.einsum('rni,rnij,rnj->rn', e30[None].repeat(len(R), 0), Jq, e30[None].repeat(len(R), 0))
                toff = np.trace(Jq[:, :, 5:, 5:], axis1=2, axis2=3)
                cang = (toff-crad)/24
                q = J.q_val(m, Y, lam).reshape(len(R), NX*NE, 30)
                mm = (q*e30[None]).sum(-1)/lam
                for i, a in enumerate((crad, cang, toff, mm)):
                    res[k, i] = a.mean(1); res_sd[k, i] = a.std(1)
                # elasticities on the shell
                t, c = J.tval(lam)
                t = float(t[0])
                def g_of(r, lam_cond):
                    u = t*(xe+lam*r*e30)
                    v = J.v_val(m, u, lam_cond)
                    return -(v*e30).sum(1)
                h = 0.05
                gp, gm = g_of(rmed*np.exp(h), lam), g_of(rmed*np.exp(-h), lam)
                el[k, 0] = float(np.mean((np.log(np.abs(gp))-np.log(np.abs(gm)))/(2*h)))
                gp, gm = g_of(rmed, lam*np.exp(h)), g_of(rmed, lam*np.exp(-h))
                el[k, 1] = float(np.mean((np.log(np.abs(gp))-np.log(np.abs(gm)))/(2*h)))
            out[f'{src}__s{s}'] = res; out[f'{src}__s{s}__sd'] = res_sd; out[f'{src}__s{s}__el'] = el
            summ[f'{src}/seed{s}'] = dict(rmed=rmed, T_off_r0=res[:, 2, 0].tolist(), T_off_rmed=np.interp(
                rmed, R, res[:, 2].mean(0)).item(), eps_r=el[:, 0].tolist(), eps_t=el[:, 1].tolist())
            print(f'{src} s{s} {time.time()-t0:.0f}s  Toff(0)={res[:, 2, 0].mean():+.3f}  '
                  f'Toff(rmed)={summ[f"{src}/seed{s}"]["T_off_rmed"]:+.3f}  eps_r={el[:, 0].mean():.3f} '
                  f'eps_t={el[:, 1].mean():.3f}', flush=True)
        out['R'] = R
        np.savez(HERE/'ray_probe.npz', **out)
        (HERE/'ray_probe.json').write_text(json.dumps(summ, indent=1))


if __name__ == '__main__':
    main()
