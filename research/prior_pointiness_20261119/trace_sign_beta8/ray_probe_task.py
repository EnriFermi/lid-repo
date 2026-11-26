"""ray_probe.py for any task: normal rays into the off-span space (coordinates where every data point is 0).

Same definitions as ray_probe.py with 25 replaced by k = 30 - dim(span): e uniform on the unit sphere of the k-dim off-span
space (numpy seed 7), y(r) = x + lambda r e, T_off(r) = off-span block trace of d q / d y (exact 0 at every y), c_rad,
c_ang = (T_off - c_rad)/(k - 1), m(r) = e . q / lambda; eps_r = d log g / d log r on the shell r = median |Z_off| at fixed
condition (exact +1), g = -e . v(t y).  32 trace points x 4 directions, 4 smallest lambdas, 3 seeds.

  python -B ray_probe_task.py --task uniform --srcs b8_ninf,b2_ninf  -> ray_probe_<task>.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import jaclib as J

HERE = Path(__file__).resolve().parent
R = np.array([0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 7, 8])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--task', required=True); p.add_argument('--srcs', required=True)
    p.add_argument('--threads', type=int, default=4)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    xall = J.points(a.task)
    span = np.flatnonzero(np.abs(xall).max(0) > 0); off = np.setdiff1d(np.arange(30), span); k = len(off)
    x = xall[:32]
    rng = np.random.default_rng(7)
    E = rng.standard_normal((32*4, k)); E /= np.linalg.norm(E, axis=1, keepdims=True)
    out_f = HERE/f'ray_probe_{a.task}.json'
    out = json.loads(out_f.read_text()) if out_f.exists() else {}
    for src in a.srcs.split(','):
        b, n = src[1:].split('_n')
        rmed = float(np.median(np.linalg.norm(J.kernel_noise(b, n, 200000, 11)[:, :k], axis=1)))
        for s in range(3):
            m, mean, scale = J.load(src, s, a.task)
            y0 = np.repeat((x-mean)/scale, 4, 0)
            e30 = np.zeros_like(y0); e30[:, off] = E
            lam_all = np.load(J.GRID/'runs'/src/f'seed{s}'/J.TASK_DIR[a.task]/'test_scale_curves.npz')['common_scales']
            prof = []; eps = []
            for kk in range(4):
                lam = float(lam_all[kk])
                Y = (y0[None]+lam*R[:, None, None]*e30[None]).reshape(-1, 30)
                Jq = J.jac_q(m, Y, lam, chunk=1024).reshape(len(R), len(y0), 30, 30)
                toff = np.trace(Jq[:, :, off][:, :, :, off], axis1=2, axis2=3)
                crad = np.einsum('ni,rnij,nj->rn', e30, Jq, e30)
                q = J.q_val(m, Y, lam).reshape(len(R), len(y0), 30)
                mm = (q*e30[None]).sum(-1)/lam
                prof.append(np.stack([toff.mean(1), (crad-(toff-crad)/(k-1)).mean(1), mm.mean(1)]))
                t = float(J.tval(lam)[0][0])
                g = lambda r: -(J.v_val(m, t*(y0+lam*r*e30), lam)*e30).sum(1)
                eps.append(float(np.mean((np.log(np.abs(g(rmed*np.exp(.05))))-np.log(np.abs(g(rmed*np.exp(-.05)))))/.1)))
            prof = np.array(prof).mean(0)
            out[f'{src}/seed{s}'] = dict(k=k, rmed=rmed, R=R.tolist(), T_off=prof[0].tolist(),
                                         c_rad_minus_c_ang=prof[1].tolist(), m=prof[2].tolist(), eps_r=eps)
            print(a.task, src, s, f'T_off(0)={prof[0, 0]:+.3f} T_off(rmed)={np.interp(rmed, R, prof[0]):+.3f} '
                  f'eps_r={np.mean(eps):.4f}', flush=True)
        out_f.write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
