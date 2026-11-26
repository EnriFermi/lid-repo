"""Is the large-lambda readout an honest plateau or the image-energy limit? Readout only, no training.

On the first 1000 val images (selection images; the test split stays closed until the winner is frozen):
  (a) mean Full and mean Response per k vs lambda (31 scales 0.01 ... 200, 16 probes), with the large-lambda limit
      of the exact readout at a clean query x:  q(x, lam) = mu + Cov(X)(x - mu)/lam^2 + O(lam^-4), so
      Response -> tr Cov(X) / lam^2 and Full -> (tr Cov(X) + ||x - mu||^2) / lam^2 (normalized units, tr Cov = 3072
      up to the fit/val difference). These depend on x only through ||x - mu||^2.
  (b) relative denoising error  E_{X ~ val images of k arrows, Z ~ N(0, I)} ||q(X + lam Z, lam) - X||^2 /
      E_{X ~ same}||X - mu||^2  (mu = fit mean image), one Z per image, vs lambda.
Writes lid_by_k.json and lid_by_k.png.

  python -B diag_lid_by_k.py runs/<leader>
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

import common as C


def main():
    run = Path(sys.argv[1])
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    ck = torch.load(run/'model.pt', map_location='cuda')
    model = C.build(ck['arch']).cuda(); model.load_state_dict(ck['ema']); model.eval()
    d = C.datasets(); x = d['val'][:1000]; y = d['val_lid'][:1000]
    trcov = float(d['fit'].double().square().sum((1, 2, 3)).mean())      # tr Cov(X) on the fit images (mean removed)
    lam = np.geomspace(0.01, 200, 31)
    F, R = C.curves(model, x, lam, probes=16, seed=3)
    energy = x.double().square().sum((1, 2, 3)).cpu().numpy()
    g = torch.Generator(device='cuda'); g.manual_seed(5)
    z = torch.randn(x.shape, generator=g, device='cuda')
    rel = np.zeros((4, len(lam)))
    with torch.no_grad():
        for j, l in enumerate(lam):
            err = []
            for a in range(0, len(x), 500):
                xb = x[a:a+500]; yb = xb+float(l)*z[a:a+500]
                q = C.posterior(model, yb, torch.full((len(xb),), float(l), device='cuda'))
                err.append((q-xb).double().square().sum((1, 2, 3)))
            err = torch.cat(err).cpu().numpy()
            for k in range(1, 5):
                rel[k-1, j] = err[y == 6*k].mean()/energy[y == 6*k].mean()
    out = dict(lam=lam.tolist(), tr_cov=trcov, n=len(y),
               full_mean={k: F[y == 6*k].mean(0).tolist() for k in range(1, 5)},
               response_mean={k: R[y == 6*k].mean(0).tolist() for k in range(1, 5)},
               energy_mean={k: float(energy[y == 6*k].mean()) for k in range(1, 5)},
               rel_denoise_error={k: rel[k-1].tolist() for k in range(1, 5)},
               corr_full_energy_at={f'{l:.3g}': float(np.corrcoef(F[:, j], energy)[0, 1]) for j, l in enumerate(lam)},
               run=run.name)
    (C.HERE/'lid_by_k.json').write_text(json.dumps(out, indent=1))
    cols = plt.cm.viridis(np.linspace(0, 0.85, 4))
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for k in range(1, 5):
        c = cols[k-1]; e = energy[y == 6*k].mean()
        axes[0].plot(lam, F[y == 6*k].mean(0), color=c, lw=1.8, label=f'k={k}')
        axes[0].plot(lam, (trcov+e)/lam**2, color=c, lw=1, ls='--')
        axes[1].plot(lam, R[y == 6*k].mean(0), color=c, lw=1.8, label=f'k={k}')
        axes[2].plot(lam, rel[k-1], color=c, lw=1.8, label=f'k={k}')
        for ax in axes[:2]:
            ax.axhline(6*k, color=c, ls=':', lw=1)
    axes[1].plot(lam, trcov/lam**2, color='0.4', lw=1, ls='--', label='tr Cov / λ²')
    for ax, t in zip(axes, ['mean Full; dashed: (tr Cov + ‖x−μ‖²)/λ² (large-λ limit)', 'mean Response; dashed: tr Cov/λ²',
                            'relative denoising error ‖q(X+λZ)−X‖² / ‖X−μ‖²']):
        ax.set_xscale('log'); ax.set_title(t, fontsize=9); ax.grid(alpha=0.25, lw=0.5)
        ax.set_xlabel('λ (normalized units; data RMS per coordinate = 1)')
    axes[0].set_yscale('log'); axes[1].set_yscale('log'); axes[0].set_ylim(1, 5000); axes[1].set_ylim(1, 5000)
    axes[2].set_ylim(0, 1.05)
    axes[1].legend(fontsize=8); axes[2].legend(fontsize=8)
    fig.suptitle(f'{run.name}: 1000 val images; dotted lines: nominal 6k', fontsize=10)
    fig.tight_layout()
    fig.savefig(C.HERE/'lid_by_k.png', dpi=130)
    print(C.HERE/'lid_by_k.png')
    for j in range(0, 31, 2):
        print(f'lam {lam[j]:8.3f}  F ' + ' '.join(f'{F[y == 6*k, j].mean():7.2f}' for k in range(1, 5))
              + '  R ' + ' '.join(f'{R[y == 6*k, j].mean():7.2f}' for k in range(1, 5))
              + '  rel ' + ' '.join(f'{rel[k-1, j]:.3f}' for k in range(1, 5))
              + f'  corr(F, energy) {out["corr_full_energy_at"][f"{lam[j]:.3g}"]:.3f}')
    print('tr Cov', trcov, 'energy per k', out['energy_mean'])


if __name__ == '__main__':
    main()
