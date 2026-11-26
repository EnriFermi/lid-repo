"""Numbers and Fig. 1 for why_lambda_conditioning.tex (Student nu = 5, D = 3072, d = 6).
W ~ Gamma(nu/2, rate nu/2) (training draw); W | clean point ~ Gamma((nu+D-d)/2, rate nu/2); sigma/lam = c/sqrt(W), c^2 = (nu-2)/nu.
  python -B numbers_and_fig.py -> numbers.json, fig_sigma_over_lambda.png
"""
import json
from pathlib import Path
import numpy as np
from scipy import stats
import mpmath as mp
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
H = Path(__file__).resolve().parent
nu, D, d = 5.0, 3072, 6
k = D-d; c = np.sqrt((nu-2)/nu)
prior = stats.gamma(a=nu/2, scale=2/nu)
post_clean = stats.gamma(a=(nu+k)/2, scale=2/nu)
W0 = 1.0
rate_tr = nu/2+k/(2*W0)          # training input with true W0 = 1, |y_perp|^2 ~ lam^2 c^2 k / W0
post_train = stats.gamma(a=(nu+k)/2, scale=1/rate_tr)
s_d2 = (nu-2)/(nu+k-2)
out = dict(nu=nu, D=D, d=d, c=c, s_d=float(np.sqrt(s_d2)),
           clean_W_mean=float(post_clean.mean()), clean_W_rel_sd=float(post_clean.std()/post_clean.mean()),
           clean_E_sigma2_over_lam2=float(c**2*(nu/2)/((nu+k)/2-1)),
           train_W_quantiles={q: float(prior.ppf(q)) for q in (0.01, 0.5, 0.99)},
           train_sigma_over_lam_quantiles={q: float(c/np.sqrt(prior.ppf(1-q))) for q in (0.01, 0.5, 0.99)},
           train_input_W0_1_posterior_mean=float(post_train.mean()),
           log10_P_W_ge={w: float(mp.log10(mp.gammainc(nu/2, nu/2*w, mp.inf, regularized=True))) for w in (10, 50, 154, 300, 614)})
(H/'numbers.json').write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
r = np.geomspace(1e-3, 10, 4000)            # r = sigma / lam ; W = c^2 / r^2 ; density in log r: p_W(W) * |dW/dlog r| = p_W * 2W
def dens(dist):
    W = c**2/r**2
    return dist.pdf(W)*2*W
cols = plt.cm.viridis([0.15, 0.55, 0.85])
fig, ax = plt.subplots(figsize=(8, 3.6))
nm = lambda f: f/f.max()
ax.plot(r, nm(dens(prior)), color=cols[0], lw=2, label='training at given λ: W ~ Gamma(ν/2, ν/2)')
ax.plot(r, nm(dens(post_train)), color=cols[1], lw=1.5, ls='--', label='posterior W at a training input with W₀ = 1')
ax.plot(r, nm(dens(post_clean)), color=cols[2], lw=2, label='posterior W at a clean point (y⊥ = 0)')
ax.axvline(np.sqrt(s_d2), color='0.4', lw=0.8, ls=':'); ax.text(np.sqrt(s_d2)*1.1, 0.5, 's_d = 0.031', fontsize=8, color='0.3')
ax.set_xscale('log'); ax.set_xlabel('σ/λ: effective Gaussian noise level relative to nominal λ'); ax.set_ylabel('density in log(σ/λ), / maximum')
ax.set_ylim(0, 1.15); ax.grid(alpha=0.25); ax.legend(fontsize=7.5, loc='upper left')
ax.set_title('Student t, ν = 5, D = 3072, d = 6', fontsize=9)
fig.tight_layout(); fig.savefig(H/'fig_sigma_over_lambda.png', dpi=150)
