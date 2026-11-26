"""Exact LID curve (Full) vs lambda for the generalized-t noise of the grid, unit coordinate variance, at the centre of
X ~ N(0, I_d) in R^D (same integral as grid_step_width.py, but with the grid's scale c = unit_variance_scale(D, beta, nu),
i.e. kernel argument |u|/c). Panels: (a) D = 30, d = 1, beta = 2 vs nu; (b) the same with lambda divided by the
predicted shift sqrt((nu + D - d)/(nu - 2)) (posterior scale of the Gaussian scale mixture at a clean point);
(c) D = 3, d = 2, beta = 2 (small D: the step also widens); (d) D = 30, d = 1, beta = 8. Shaded: outside the protocol
lambda grid [0.0039, 999]. Output: exact_curve_vs_nu.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from scipy.special import logsumexp

sys.path.insert(0, '/home/coder/project/lid-repo/worktrees/lid-gent-flow-20261120')
from models.native_gent import unit_variance_scale   # noqa: E402

HERE = Path(__file__).resolve().parent
LAM = np.exp(np.linspace(-10, 8, 600))
NUS = [2.5, 3, 5, 10, 30, np.inf]
cols = plt.cm.viridis(np.linspace(0, 0.85, len(NUS)))


def curve(d, D, beta, nu):
    c = unit_variance_scale(D, beta, nu)
    s = np.exp(np.linspace(np.log(1e-8), np.log(stats.chi(d).isf(1e-14)), 4000))
    logw = stats.chi(d).logpdf(s)+np.log(s)
    if np.isinf(nu):
        logk = lambda r: -r**beta/beta; g = lambda r: r**beta
    else:
        logk = lambda r: -(nu+D)/beta*np.log1p(r**beta/nu); g = lambda r: (nu+D)*r**beta/(nu+r**beta)
    return np.array([np.exp(logsumexp(logw+logk(s/(l*c)), b=g(s/(l*c)))-logsumexp(logw+logk(s/(l*c)))) for l in LAM])


fig, axes = plt.subplots(1, 4, figsize=(20, 5), sharey=True)
panels = [(30, 1, 2, False, '(a) D = 30, d = 1, β = 2 (Student t)'),
          (30, 1, 2, True, '(b) same, λ divided by √((ν+D−d)/(ν−2))'),
          (3, 2, 2, False, '(c) D = 3, d = 2, β = 2: the step also widens'),
          (30, 1, 8, False, '(d) D = 30, d = 1, β = 8')]
for ax, (D, d, beta, collapse, title) in zip(axes, panels):
    for c, nu in zip(cols, NUS):
        f = curve(d, D, beta, nu)/d
        x = LAM/np.sqrt((nu+D-d)/(nu-2)) if (collapse and np.isfinite(nu)) else LAM
        ax.semilogx(x, f, color=c, lw=2, label=f'ν = {"∞" if np.isinf(nu) else nu}')
    if not collapse:
        ax.axvspan(LAM[0], 0.00390625, color='0.85', zorder=0); ax.axvspan(999, LAM[-1], color='0.85', zorder=0)
    ax.axhline(0.5, color='0.6', lw=0.8, ls=':')
    ax.set_xlim(LAM[0], LAM[-1]); ax.set_title(title, fontsize=11); ax.grid(alpha=0.25, which='both')
    ax.set_xlabel('λ / predicted shift' if collapse else 'λ (noise scale, unit coordinate variance)')
axes[0].set_ylabel('exact Full / d'); axes[0].legend(fontsize=9, loc='lower left')
fig.suptitle('Exact LID curve at the centre of a Gaussian blob X ~ N(0, I_d) in R^D, generalized-t noise with unit '
             'coordinate variance: lower ν shifts the curve to larger λ; at D = 30 the shape stays (grey = outside the protocol λ grid)',
             fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(HERE/'exact_curve_vs_nu.png', dpi=130)
print(HERE/'exact_curve_vs_nu.png')
