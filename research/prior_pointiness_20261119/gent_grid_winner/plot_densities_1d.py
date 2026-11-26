"""Densities of the 21 noise sources of the beta x nu grid in one dimension (D = 1), unit variance.

p(x) = k(|x| / s) / Z with k(r) = (1 + r^beta / nu)^(-(nu + 1) / beta)  (finite nu),  exp(-r^beta / beta)  (nu = inf),
the ball (beta = inf) = uniform on [-sqrt 3, sqrt 3]; s = models.native_gent.unit_variance_scale(1, beta, nu) (the scale
the trainer uses, with D = 1). Z in closed form: 2 s nu^(1/beta) B(1/beta, nu/beta) / beta, or 2 s beta^(1/beta - 1)
Gamma(1/beta). Checked numerically: total mass 1 and variance 1 for every source.
Note: in training D = 30; one coordinate of the 30-dimensional radial noise is NOT this 1D density (except the Gaussian).
Output: densities_1d.png (top: linear scale; bottom: log scale, tails).
"""
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad
from scipy.special import betaln, gammaln

sys.path.insert(0, '/home/coder/project/lid-repo/worktrees/lid-gent-flow-20261120')
from models.native_gent import unit_variance_scale   # noqa: E402

HERE = Path(__file__).resolve().parent
BETAS, NUS = [2, 3, 4, 8], [3, 5, 10, 30, math.inf]


def density(beta, nu):
    if math.isinf(beta):
        a = math.sqrt(3)
        return lambda x: np.where(np.abs(x) <= a, 1/(2*a), 0.0)
    s = unit_variance_scale(1, beta, nu)
    if math.isinf(nu):
        logz = math.log(2*s)+(1/beta-1)*math.log(beta)+gammaln(1/beta)
        return lambda x: np.exp(-(np.abs(x)/s)**beta/beta-logz)
    logz = math.log(2*s)+math.log(nu)/beta+betaln(1/beta, nu/beta)-math.log(beta)
    return lambda x: np.exp(-(nu+1)/beta*np.log1p((np.abs(x)/s)**beta/nu)-logz)


def check(p, beta, nu):
    edge = math.sqrt(3) if math.isinf(beta) else np.inf
    mass = 2*quad(lambda x: float(p(x)), 0, edge, limit=500)[0]
    var = 2*quad(lambda x: x*x*float(p(x)), 0, edge, limit=500)[0]
    assert abs(mass-1) < 1e-6 and abs(var-1) < 1e-4, (beta, nu, mass, var)


cols = plt.cm.viridis(np.linspace(0, 0.85, len(NUS)))
fig, axes = plt.subplots(2, 4, figsize=(17, 8), sharey='row')
x_lin = np.linspace(-4, 4, 4001); x_log = np.linspace(0, 20, 4001)
gauss, ball = density(2, math.inf), density(math.inf, math.inf)
check(ball, math.inf, math.inf)
for j, b in enumerate(BETAS):
    for c, n in zip(cols, NUS):
        p = density(b, n); check(p, b, n)
        lab = f'ν = {"∞" if math.isinf(n) else n}'
        axes[0, j].plot(x_lin, p(x_lin), color=c, lw=1.8, label=lab)
        axes[1, j].semilogy(x_log, p(x_log), color=c, lw=1.8, label=lab)
    if b != 2:
        axes[0, j].plot(x_lin, gauss(x_lin), 'k--', lw=1, label='Gaussian (β=2, ν=∞)')
        axes[1, j].semilogy(x_log, gauss(x_log), 'k--', lw=1, label='Gaussian (β=2, ν=∞)')
    if b == 8:
        axes[0, j].plot(x_lin, ball(x_lin), color='0.45', ls='-.', lw=1.3, label='ball (β=∞), uniform')
        axes[1, j].semilogy(x_log, np.maximum(ball(x_log), 1e-300), color='0.45', ls='-.', lw=1.3, label='ball (β=∞), uniform')
    axes[0, j].set_title(f'β = {b}' + (' (Student t row)' if b == 2 else ''), fontsize=12)
    axes[1, j].set_ylim(1e-10, 2); axes[1, j].set_xlabel('x')
    axes[0, j].set_xlabel('x'); axes[0, j].legend(fontsize=8, loc='upper right')
    for ax in axes[:, j]:
        ax.grid(alpha=0.25)
axes[0, 0].set_ylabel('density p(x), linear'); axes[1, 0].set_ylabel('density p(x), log scale')
fig.suptitle('Noise sources of the β × ν grid in one dimension, each scaled to variance 1:  '
             'p(x) ∝ (1 + |x/s|^β / ν)^(−(ν+1)/β);  ν = ∞: exp(−|x/s|^β / β)\n'
             'larger β = flatter top and faster fall-off of the core;  smaller ν = heavier power tail ∝ |x|^(−(ν+1))',
             fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(HERE/'densities_1d.png', dpi=130)
print(HERE/'densities_1d.png')
