"""How tail heaviness of the noise Z behaves as the dimension D grows: radial vs coordinatewise Student t.

Radial t_nu: Z = G / sqrt(V/nu), G ~ N(0, I_D), V ~ chi2_nu (one random scale for the whole vector).
Coordinatewise t_nu: Z_i ~ t_nu independently (as in a product kernel).
Metrics over N samples of Z: sd(log ||Z||) and P(||Z|| > 2 * median ||Z||).
Run: /home/coder/project/lid-repo/.venv/bin/python tails_vs_dimension.py
"""
import json
import numpy as np
from scipy.special import polygamma

rng = np.random.default_rng(0)
N = 20000
rows = []
for D in (2, 32, 784, 3072):
    for nu in (None, 10, 5, 3):
        out = {"D": D, "nu": "gauss" if nu is None else nu}
        for kind in ("radial", "coordinatewise"):
            if nu is None and kind == "coordinatewise":
                continue
            norms = np.empty(N)
            for s in range(0, N, 2000):
                n = min(2000, N - s)
                if nu is None:
                    z2 = rng.chisquare(D, n)
                elif kind == "radial":
                    z2 = rng.chisquare(D, n) * nu / rng.chisquare(nu, n)
                else:
                    z2 = (rng.standard_t(nu, (n, D)) ** 2).sum(1)
                norms[s:s + n] = np.sqrt(z2)
            key = "gauss" if nu is None else kind
            out[f"{key}_sd_log_norm"] = float(np.log(norms).std())
            out[f"{key}_p_norm_gt_2median"] = float((norms > 2 * np.median(norms)).mean())
        if nu is not None:  # exact value for radial t: ||Z||^2 / D ~ F(D, nu)
            out["radial_sd_log_norm_exact"] = float(0.5 * np.sqrt(polygamma(1, D / 2) + polygamma(1, nu / 2)))
        rows.append(out)
        print(out)
json.dump(rows, open("tails_vs_dimension.json", "w"), indent=1)
