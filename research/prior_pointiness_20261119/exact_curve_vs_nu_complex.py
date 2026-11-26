"""Exact LID curve (Full) vs lambda for Student-t noise (beta = 2, unit coordinate variance) on structures more complex
than one Gaussian blob, in R^30.

Method (exact for beta = 2): Student noise is a Gaussian scale mixture Z = sigma G, G ~ N(0, I_30),
sigma^2 = (nu - 2)/W, W ~ chi^2_nu. Its score is psi(u) = E[1/sigma^2 | U = u] u, hence the generalized Full
E[U . psi(U) | Y = y] = E_{sigma ~ p(sigma | Y = y)}[ Full_Gauss(y, lambda sigma) ], with
p(sigma | y) ∝ p(sigma) p_Gauss(y; lambda sigma), p_Gauss(y; tau) = density of Y = X + tau G at y. Full_Gauss and
p_Gauss are closed forms for Gaussian(-mixture) data. 1-D quadrature over W (log grid).
Check: one blob (d = 1) reproduces the direct radial integral (lambda(Full = d/2) ratio 5.61 at nu = 3, D = 30).
Panels: (a) multi-scale Gaussian N(0, diag(1, 0.1^2, 0.01^2)) at its centre; (b) N(0, I_20) at its centre (high LID,
D - d = 10); (c) the gaussian4 task law (1/4 each N(c_k, 9^-k I_5), c_k = (3,3), (-3,-3), (3,-3), (-3,3) for k = 0..3 as in lid_benchmarks/generators/utils/pca.py, raw coefficients,
protocol lambda = raw / 0.8042), mean over 200 test points; (d) gaussian4 at the centre of its smallest component.
Output: exact_curve_vs_nu_complex.png
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from scipy.special import logsumexp

HERE = Path(__file__).resolve().parent
D = 30
LAM = np.exp(np.linspace(-9, 6, 240))
NUS = [2.5, 3, 5, 10, 30, np.inf]
cols = plt.cm.viridis(np.linspace(0, 0.85, len(NUS)))
SCALE_G4 = 0.8042146563529968                     # gaussian4 normalisation scale (checkpoint), lambda_raw = lambda * scale
CENTERS = [(3, 3), (-3, -3), (3, -3), (-3, 3)]          # generator gaussian4_pca: component k has std 3^-k (fixed 21.11 17:45)


def aniso(a):
    a2 = np.asarray(a, float)**2; d = len(a2)
    def f(tau):                                   # tau: array -> (Full_Gauss, log p_Gauss(0; tau)) at the centre
        t2 = tau[..., None]**2
        return (a2/(a2+t2)).sum(-1), -0.5*np.log(a2+t2).sum(-1)-(D-d)*np.log(tau)
    return f


def gaussian4(y):                                 # y: (30,) raw point
    yy, rest = y[:5], float((y[5:]**2).sum())
    def f(tau):
        t2 = tau**2; logw, A = [], []
        for k in range(4):
            c = np.zeros(5); c[:2] = CENTERS[k]; s2 = 9.0**(-k); v = s2+t2
            r2 = ((yy-c)**2).sum()
            logw.append(np.log(0.25)-0.5*r2/v-2.5*np.log(v))
            A.append(5*s2*t2/v+(t2/v)**2*r2)    # E||X - y||^2 within component k: 5 var + |m - y|^2
        logw = np.stack(logw); w = np.exp(logw-logw.max(0)); w /= w.sum(0)
        full = ((w*np.stack(A)).sum(0)+rest)/t2
        logp = logsumexp(logw, axis=0)-rest/(2*t2)-(D-5)*np.log(tau)
        return full, logp
    return f


def student_full(f, nu, lam_unit=1.0):
    """Full(lambda) for Student noise; f(tau) closed forms in data units; lambda_data = lambda * lam_unit."""
    if np.isinf(nu):
        return f(LAM*lam_unit)[0]
    W = np.exp(np.linspace(np.log(1e-4*nu), np.log(30*(nu+D)), 3000))
    logpw = stats.chi2(nu).logpdf(W)+np.log(W)
    sig = np.sqrt((nu-2)/W)
    out = []
    for l in LAM:
        full, logp = f(l*lam_unit*sig)
        a = logpw+logp
        out.append(np.exp(logsumexp(a, b=full)-logsumexp(a)))
    return np.array(out)


def half_point(curve, d):
    return np.exp(np.interp(-d/2, -curve, np.log(LAM)))


# check against the direct radial integral (exact_curve_vs_nu.py): one blob d = 1, D = 30
g = student_full(aniso([1.0]), np.inf); s = student_full(aniso([1.0]), 3)
print('check blob d=1, nu=3: lambda(Full=1/2) ratio', round(half_point(s, 1)/half_point(g, 1), 2), '(direct integral 5.61)')

te = np.load('/home/coder/project/lid-repo/data/lid_benchmarks_exact/benchmarks/e8_gaussian4_pca/test/coefficients.npy').reshape(-1, 30)[:200]
fig, axes = plt.subplots(1, 4, figsize=(21, 5.2))
cases = [('(a) multi-scale Gaussian N(0, diag(1, 0.1², 0.01²)), centre', [aniso([1.0, 0.1, 0.01])], 1.0, 3),
         ('(b) N(0, I_20) in R^30, centre (high LID)', [aniso([1.0]*20)], 1.0, 20),
         ('(c) gaussian4 task law, mean over 200 test points', [gaussian4(y) for y in te], SCALE_G4, 5),
         ('(d) gaussian4, centre of the smallest component', [gaussian4(np.r_[-3.0, 3.0, np.zeros(28)])], SCALE_G4, 5)]
for ax, (title, fs, unit, d) in zip(axes, cases):
    for c, nu in zip(cols, NUS):
        curve = np.mean([student_full(f, nu, unit) for f in fs], 0)
        ax.semilogx(LAM, curve, color=c, lw=2, label=f'ν = {"∞" if np.isinf(nu) else nu}')
    ax.axvspan(LAM[0], 0.00390625, color='0.85', zorder=0)
    ax.set_xlim(LAM[0], LAM[-1]); ax.set_title(title, fontsize=10.5); ax.grid(alpha=0.25, which='both')
    ax.set_xlabel('λ (protocol units, unit coordinate variance)'); ax.axhline(d, color='0.6', lw=0.8, ls=':')
    print(title, 'done', flush=True)
axes[0].set_ylabel('exact Full'); axes[0].legend(fontsize=9, loc='lower left')
fig.suptitle('Exact LID curve, Student-t noise (β = 2) with unit coordinate variance, data in R^30: lower ν shifts '
             'the curve to larger λ; grey = below the protocol λ grid (0.0039)', fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(HERE/'exact_curve_vs_nu_complex.png', dpi=130)
print(HERE/'exact_curve_vs_nu_complex.png')
