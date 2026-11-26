"""Plots and the interpolation check for ray_probe.npz (gaussian4; see ray_probe.py for definitions).

Profiles (ray_profiles.png): mean over 3 seeds, 64 points x 4 normal directions and the 4 smallest lambdas of
  T_off(r)            normal-block trace of d q / d y at y = x + lambda r e   (exact 0)
  c_rad(r) - c_ang(r) radial minus mean angular diagonal element             (exact 0)
  m(r) = e . q / lambda  normal displacement of the denoiser, units of lambda (exact 0; > 0 = noise under-removed)
and, in the first column, the density of r = |Z_perp| for Z ~ the model's kernel (where training inputs lie).

Interpolation check (ray_scatter.png, ray_analysis.json).  Cubic odd model of the radial profile q_perp = lambda h(r) e,
h(r) = a r + b r^3, pinned at the shell radius R0 by c_ang = h(R0)/R0 and c_rad = h'(R0):
  T_off(0) = 25 a = 12.5 (3 c_ang - c_rad),   T_off(R0) = c_rad + 24 c_ang,
  T_off(0) - T_off(R0) = -13.5 (c_rad - c_ang)(R0).
Per model and lambda (mean over 64 points x 4 directions), with R0 = median of |Z_perp| (linear interpolation on the
r grid): predicted = -13.5 (c_rad - c_ang)(R0), measured = T_off(0) - T_off(R0).

  python -B ray_analysis.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
Z = np.load(HERE/'ray_probe.npz')
R = Z['R']
SUM = json.loads((HERE/'ray_probe.json').read_text())
SRCS = sorted({k.split('__')[0] for k in Z.files if k.endswith('__s0')})


def prof(src):
    a = np.array([Z[f'{src}__s{s}'] for s in range(3)])        # (3, 4 lam, 4 qty, R)
    return a


def label(src):
    b, n = src[1:].split('_n')
    return f'β={b}, ν={"∞" if n == "inf" else n}'


def main():
    rows = [('β = 8 by ν', [s for s in ['b8_ninf', 'b8_n30', 'b8_n10', 'b8_n5', 'b8_n2.5'] if s in SRCS]),
            ('β = 2 by ν', [s for s in ['b2_ninf', 'b2_n5', 'b2_n2.5'] if s in SRCS]),
            ('ν = ∞ by β', [s for s in ['b8_ninf', 'b4_ninf', 'b3_ninf', 'b2_ninf'] if s in SRCS])]
    edges = Z['hist_edges']; mid = (edges[1:]+edges[:-1])/2
    fig, axs = plt.subplots(3, 4, figsize=(17, 11), sharex=True)
    for i, (title, srcs) in enumerate(rows):
        cols = plt.cm.viridis(np.linspace(0.0, 0.85, max(len(srcs), 2)))
        for src, col in zip(srcs, cols):
            a = prof(src)
            axs[i, 0].plot(mid, Z[f'{src}__hist'], color=col, lw=1.6, label=label(src))
            axs[i, 1].plot(R, a[:, :, 2].mean((0, 1)), color=col, lw=1.8, marker='o', ms=3, label=label(src))
            axs[i, 2].plot(R, (a[:, :, 0]-a[:, :, 1]).mean((0, 1)), color=col, lw=1.8, marker='o', ms=3)
            axs[i, 3].plot(R, a[:, :, 3].mean((0, 1)), color=col, lw=1.8, marker='o', ms=3)
        axs[i, 0].set_ylabel(title)
        axs[i, 0].legend(fontsize=8)
        for ax in axs[i, 1:]:
            ax.axhline(0, color='0.5', lw=0.8)
    axs[0, 0].set_title('density of r = |Z_⊥| (training inputs\nat scale λ have |y_⊥| = λ r)')
    axs[0, 1].set_title('normal-block trace T_off(r) (exact 0)')
    axs[0, 2].set_title('c_rad(r) − c_ang(r) (exact 0)')
    axs[0, 3].set_title('m(r) = e·q / λ (exact 0)')
    axs[1, 2].set_ylim(-0.08, 0.08); axs[0, 2].set_ylim(-0.08, 0.08); axs[2, 2].set_ylim(-0.08, 0.08)
    for ax in axs[-1]:
        ax.set_xlabel('r = |y_⊥| / λ along a normal ray from a clean point')
    fig.suptitle('gaussian4, learned normal block along normal rays; mean over 3 seeds, 64 points × 4 directions, '
                 'λ = 0.0039–0.015')
    fig.tight_layout()
    fig.savefig(HERE/'ray_profiles.png', dpi=120)

    # interpolation check
    pts, out = [], {}
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    allsrc = [s for s in ['b8_ninf', 'b8_n30', 'b8_n10', 'b8_n5', 'b8_n2.5', 'b4_ninf', 'b3_ninf', 'b2_ninf', 'b2_n5',
                          'b2_n2.5'] if s in SRCS]
    cols = plt.cm.viridis(np.linspace(0.0, 0.9, len(allsrc)))
    for src, col in zip(allsrc, cols):
        r0 = SUM[f'{src}/seed0']['rmed']
        a = prof(src)                                           # (3, 4, 4, R)
        crad = np.array([[np.interp(r0, R, a[s, k, 0]) for k in range(4)] for s in range(3)])
        cang = np.array([[np.interp(r0, R, a[s, k, 1]) for k in range(4)] for s in range(3)])
        t0 = a[:, :, 2, 0]
        tr0 = np.array([[np.interp(r0, R, a[s, k, 2]) for k in range(4)] for s in range(3)])
        pred = -13.5*(crad-cang); meas = t0-tr0
        pts.append(np.stack([pred.ravel(), meas.ravel()], 1))
        ax.scatter(pred.ravel(), meas.ravel(), s=18, color=col, label=label(src))
        out[src] = dict(R0=r0, T_off_0=t0.mean(), T_off_R0=tr0.mean(), pred_mean=pred.mean(), meas_mean=meas.mean(),
                        c_rad_minus_c_ang_R0=(crad-cang).mean())
    P = np.concatenate(pts)
    lim = np.abs(P).max()*1.05
    ax.plot([-lim, lim], [-lim, lim], color='0.5', lw=0.8)
    ax.axhline(0, color='0.8', lw=0.6); ax.axvline(0, color='0.8', lw=0.6)
    ax.set_xlabel('predicted −13.5 (c_rad − c_ang) at R0 = median |Z_⊥|')
    ax.set_ylabel('measured T_off(0) − T_off(R0)')
    ax.set_title('Cubic-interpolation check (one dot = model × λ)')
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(HERE/'ray_scatter.png', dpi=130)
    c = np.corrcoef(P[:, 0], P[:, 1])[0, 1]
    slope = float(np.polyfit(P[:, 0], P[:, 1], 1)[0])
    sign_agree = float(np.mean(np.sign(P[:, 0]) == np.sign(P[:, 1])))
    out['_check'] = dict(pearson=float(c), slope=slope, sign_agreement=sign_agree, n=len(P))
    (HERE/'ray_analysis.json').write_text(json.dumps(out, indent=1, default=float))
    for k, v in out.items():
        print(k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()})


if __name__ == '__main__':
    main()
