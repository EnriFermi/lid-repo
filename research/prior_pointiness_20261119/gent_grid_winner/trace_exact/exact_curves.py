"""Where the EXACT trace curve descends, per source: mean over the 256 trace points of T_exact(lam) per task and
source (trace_exact/<task>.npz), the lambda where it first falls below d/2 (log-linear interpolation on the grid), and
the shift against the Gaussian source in grid steps (one step = factor 1.56 in lambda).  Also the per-coordinate RMS of
the restricted kernel in d dims (sqrt(E|Z_a|^2 / d), Z_a with density proportional to f(|z| / s) on R^d), which sets the
on-manifold noise scale (Gaussian: 1).

  python -B exact_curves.py   -> exact_curves.json, exact_trace_curves.png
"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy import integrate
import torch

import kern

HERE = Path(__file__).resolve().parent
DIMS = dict(spiral=1, uniform=20, exp=2, crescent=3, gaussian4=5, spaghetti=1, sphere4=5)
AMB = dict(spiral=2, uniform=20, exp=3, crescent=3, gaussian4=5, spaghetti=20, sphere4=6)   # dims of the data subspace


def restricted_rms(src, d):
    la = math.log(2)+(d/2)*math.log(math.pi)-math.lgamma(d/2)
    f = lambda r: r*r*math.exp(la+(d-1)*math.log(r)+float(src.log_density_restricted(torch.tensor(r*r, dtype=torch.float64), d))) if r > 0 else 0
    m2, _ = integrate.quad(f, 0, np.inf, limit=500)
    return math.sqrt(m2/d)


def crossing(lam, curve, level):
    below = np.nonzero(curve < level)[0]
    if len(below) == 0 or below[0] == 0:
        return None
    j = below[0]
    a, b = curve[j-1], curve[j]
    t = (a-level)/(a-b)
    return float(math.exp(math.log(lam[j-1])+t*(math.log(lam[j])-math.log(lam[j-1]))))


def main():
    out = dict(restricted_rms={}, crossing={})
    srcs = kern.sources()
    for task, short in kern.SHORT.items():
        f = HERE/f'{short}.npz'
        if not f.exists():
            continue
        z = np.load(f); T = z['T']; lam = z['lam']; tags = list(z['sources'])
        d = DIMS[short]
        mean = np.nanmean(T, 1)
        cr = {t: crossing(lam, mean[i], d/2) for i, t in enumerate(tags)}
        g = cr['b2_ninf']
        out['crossing'][short] = {t: dict(lam_half=c, shift_steps=(math.log(c/g)/math.log(lam[1]/lam[0]) if c and g else None))
                                  for t, c in cr.items()}
        out.setdefault('mean_curves', {})[short] = {t: mean[i].tolist() for i, t in enumerate(tags)}
    for src in srcs:
        out['restricted_rms'][src.tag] = {short: restricted_rms(src, AMB[short]) for short in AMB}
    (HERE/'exact_curves.json').write_text(json.dumps(out, indent=1))
    tasks = [t for t in ['spiral', 'uniform', 'exp', 'crescent', 'gaussian4', 'spaghetti', 'sphere4'] if t in out['crossing']]
    fig, axes = plt.subplots(2, 4, figsize=(19, 8.2))
    cmap = plt.get_cmap('viridis')
    for ax, short in zip(axes.flat, tasks):
        z = np.load(HERE/f'{short}.npz'); lam = z['lam']
        for src in srcs:
            if src.tag not in out['mean_curves'][short]:
                continue
            nu_i = kern.NUS.index(src.tag.split('_n')[1])
            ls = {'2': '-', '3': '--', '4': '-.', '8': ':'}[src.tag[1:].split('_n')[0]]
            ax.plot(lam, out['mean_curves'][short][src.tag], ls, color=cmap(nu_i/(len(kern.NUS)-1)), lw=2.2 if src.gaussian else 1.2,
                    label=src.tag if short == tasks[0] else None)
        ax.set_xscale('log'); ax.axhline(DIMS[short], color='0.6', lw=0.8)
        ax.set_title(f'{short} (d={DIMS[short]})'); ax.set_xlabel('λ (protocol units)'); ax.set_ylabel('mean exact trace')
    axes.flat[-1].axis('off')
    h, l = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(h, l, ncol=3, fontsize=8, title='source b<β>_n<ν>  (colour = ν, line style = β)', loc='center')
    fig.suptitle('Exact Jacobian trace of the posterior mean under each noise law, mean over the 256 trace points', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(HERE/'exact_trace_curves.png', dpi=120)
    for short in tasks:
        row = {t: (round(v['shift_steps'], 1) if v['shift_steps'] is not None else None) for t, v in out['crossing'][short].items()}
        print(short, 'shift of the d/2 crossing vs Gaussian (grid steps):', row)


if __name__ == '__main__':
    main()
