"""Shape of the training shell in the normal space for every (beta, nu) kernel, and its relation to the signed error.

Random variable: Z ~ the unit-coordinate-variance radial generalized-t kernel in R^30 (jaclib.kernel_noise, 4e5 draws,
numpy seed 3); rho = |Z_perp| = norm of the last D - d coordinates (the radial law of rho does not depend on which
coordinates, by radial symmetry).  For D - d = 25 (gaussian4, sphere4), 27 (crescent), 28 (exp), 29 (spiral, spaghetti
off-span: 10 for spaghetti / uniform, see below) the script reports:
  med      = median of rho
  sdlog    = standard deviation of log rho over Z ~ kernel
  q05, q95 = 5% and 95% quantiles of rho / med
  s_d^2    = coordinate variance of the kernel restricted to the d-plane (BOARD 4k), = E[|Z_A|^2 / d | Z_perp = 0]
  w2_med   = E[|Z_A|^2 / d | |Z_perp| in a 2% window around med]  (along-plane spread at a typical training input)
Then the Spearman rank correlation over the 24 kernels between sdlog (D - d = 25) and the gaussian4 off-span block
T_off (jac_blocks.json, mean over 3 seeds and the 4 smallest lambdas), and between sdlog and the signed error map
(signed_map.json) per task.

  python -B kernel_facts.py  -> kernel_facts.json
"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

import jaclib as J

HERE = Path(__file__).resolve().parent
BETAS = ['2', '3', '4', '8']
NUS = ['2.5', '3', '5', '10', '30', 'inf']
DD = dict(gaussian4=25, sphere4=25, crescent=27, exp=28, spiral=29, spaghetti=29, uniform=10)
DT = dict(gaussian4=5, sphere4=5, crescent=3, exp=2, spiral=1, spaghetti=1, uniform=20)


def main():
    out = {}
    for b in BETAS:
        for n in NUS:
            Z = J.kernel_noise(b, n, 400000, 3)
            row = {}
            for dd in sorted(set(DD.values())):
                rho = np.linalg.norm(Z[:, 30-dd:], axis=1)
                za2 = (Z[:, :30-dd]**2).sum(1)/(30-dd)
                med = float(np.median(rho))
                win = np.abs(rho/med-1) < 0.01
                row[dd] = dict(med=med, sdlog=float(np.log(rho).std()), q05=float(np.quantile(rho, .05)/med),
                               q95=float(np.quantile(rho, .95)/med), w2_med=float(za2[win].mean()),
                               p_half=float((rho < med/2).mean()))
            out[f'b{b}_n{n}'] = row
    # s_d^2 from radial moments (exact, BOARD 4k): s_d^2 = h(d)/h(D), h(j) = M(j+1)/(j M(j-1))
    for b in BETAS:
        for n in NUS:
            for dd, d in ((25, 5), (27, 3), (28, 2), (29, 1), (10, 20)):
                out[f'b{b}_n{n}'][dd]['s_d2'] = s_d2(b, n, d)
    jb = json.loads((HERE/'jac_blocks.json').read_text())
    sm = json.loads((HERE/'signed_map.json').read_text())
    keys = [f'b{b}_n{n}' for b in BETAS for n in NUS]
    corr = {}
    if 'gaussian4' in jb:
        toff = [np.mean([np.mean([r['T_off'] for r in jb['gaussian4'][f'{k}/seed{s}']['rows']]) for s in range(3)])
                for k in keys]
        sd = [out[k][25]['sdlog'] for k in keys]
        corr['gaussian4_Toff_vs_sdlog25'] = float(spearmanr(sd, toff)[0])
    for task, dd in DD.items():
        sd = [out[k][dd]['sdlog'] for k in keys]
        e = [sm[task][k]['mean'] for k in keys]
        corr[f'{task}_signed_vs_sdlog'] = float(spearmanr(sd, e)[0])
        corr[f'{task}_signed_vs_s_d2'] = float(spearmanr([out[k][dd]['s_d2'] for k in keys], e)[0])
    out['spearman'] = corr
    (HERE/'kernel_facts.json').write_text(json.dumps(out, indent=1))
    print('sdlog of |Z_perp| (D-d = 25); median; s_5^2; w2 at median')
    for b in BETAS:
        print(' b', b, '  '.join(f'{out[f"b{b}_n{n}"][25]["sdlog"]:.3f}/{out[f"b{b}_n{n}"][25]["med"]:.2f}/'
                                 f'{out[f"b{b}_n{n}"][25]["s_d2"]:.2f}/{out[f"b{b}_n{n}"][25]["w2_med"]:.2f}'
                                 for n in NUS))
    print(json.dumps(corr, indent=1))


def s_d2(b, n, d, D=30):
    b = float(b)
    def logk(r):
        return -r**b/b if n == 'inf' else -(float(n)+D)/b*np.log1p(r**b/float(n))
    def M(j):
        u = np.linspace(-12, 60.0 if n != 'inf' else np.log(40.0), 400001); r = np.exp(u)
        lw = (j+1)*u+logk(r); mx = lw.max()
        return np.exp(mx)*np.trapezoid(np.exp(lw-mx), u)
    h = lambda j: M(j+1)/(j*M(j-1))
    return float(h(d)/h(D))


if __name__ == '__main__':
    main()
