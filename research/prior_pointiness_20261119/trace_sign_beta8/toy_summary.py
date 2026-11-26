"""Summary of the CPU retraining runs in toy/ (see toy_train.py): T_off at clean points and the ray profile m(r).

T_off = mean over the 256 gaussian4 trace points and the 4 smallest protocol lambdas of the off-span block trace of
d q / d y (exact 0).  m(r) = mean over 64 points x 64 normal directions and the 4 lambdas of e . q(x + lambda r e)/lambda
(exact 0).  sigma = sd_{Z ~ law}(log |Z_off|), |Z_off| = norm of the 25 off-span coordinates (2e5 draws, seed 5).

  python -B toy_summary.py -> toy_summary.json, toy_profiles.png
"""
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

import toy_train as T

HERE = Path(__file__).resolve().parent


def sigma(law):
    g = torch.Generator().manual_seed(5)
    z = T.noise(law, 200000, g).double().numpy()
    return float(np.log(np.linalg.norm(z[:, 5:], axis=1)).std())


def main():
    runs = [json.loads(Path(f).read_text()) for f in sorted(glob.glob(str(HERE/'toy'/'*_n6000_*.json')))]
    groups = {}
    for r in runs:
        groups.setdefault((r['law'], r['heads']), []).append(r)
    out = {}
    fig, ax = plt.subplots(figsize=(7, 4.6))
    keys = sorted(groups, key=lambda k: (k[1], sigma(k[0])))
    cols = plt.cm.viridis(np.linspace(0, 0.85, len(keys)))
    for (law, heads), col in zip(keys, cols):
        rs = groups[(law, heads)]
        s = sigma(law)
        toff = [r['T_off_mean'] for r in rs]
        m = np.mean([np.mean([row['m_profile'] for row in r['rows']], 0) for r in rs], 0)
        out[f'{law}/h{heads}'] = dict(sigma=s, seeds=[r['seed'] for r in rs], T_off=toff, T_off_mean=float(np.mean(toff)),
                                     m_profile=m.tolist(), ray_r=rs[0]['ray_r'])
        ax.plot(rs[0]['ray_r'], m, color=col, lw=1.8, marker='o', ms=3, ls='-' if heads == 1 else '--',
                label=f'{law} ({"velocity only" if heads == 1 else "two heads"}), σ={s:.3f}, T_off={np.mean(toff):+.2f}')
        print(f'{law:12s} h{heads} sigma={s:.3f} T_off seeds {["%+.3f" % v for v in toff]} mean {np.mean(toff):+.3f}')
    ax.axhline(0, color='0.5', lw=0.8)
    ax.set_ylim(-0.06, 0.12)
    ax.set_xlabel('r = |y_⊥| / λ along a normal ray from a clean point')
    ax.set_ylabel('m(r) = e·q / λ (exact 0)')
    ax.set_title('CPU retraining on gaussian4 data, only the noise-radius law differs')
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(HERE/'toy_profiles.png', dpi=130)
    (HERE/'toy_summary.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
