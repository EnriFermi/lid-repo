import sys; sys.path.insert(0, "/home/coder/project/lid-repo/paper/notes/prior_pointiness_20261119")
import numpy as np
from scipy import stats
import toy_step_shape as T   # reuses LAM grid, full_from_profile, gen_gauss, student, crossings
for d in (2, 20):
    out = {}
    for beta in (2.5, 3, 4, 6, 8, 16, 32):
        lk, g, _ = T.gen_gauss(30, beta); f = T.full_from_profile(d, lk, g)
        a, m, b = T.crossings(f, d); out[f"b{beta}"] = round(b - a, 3)
    # uniform ball profile 1{r < R}: Full = lam d/dlam log F_chi_d(R/lam)... with R = 1 (shape only)
    x = np.log(T.LAM); F = stats.chi(d).logcdf(T.LAM); full = np.gradient(F, x)
    a, m, b = T.crossings(full, d); out["ball"] = round(b - a, 3)
    print("d", d, out)
