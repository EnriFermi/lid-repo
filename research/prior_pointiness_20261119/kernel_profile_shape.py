"""Shape of the kernel profile k(r) = K(u), r = ||u||, the only kernel input of Full at a clean point:
Full(x, lam) = lam d/dlam log E_X[ k(||x - X|| / lam) ]  (the lam^-D normalisation cancels D).
A pure rescaling of k only shifts the LID curve along log lam, so compare shapes after rescaling every profile
to the same half-width r_half (k(r_half) = k(0)/2). Reported: k(t * r_half) / k(0) for t = 2, 3, 5, 10.
Gaussian: 2^(-t^2) at any D. Radial generalized Gaussian exp(-r^beta / c): 2^(-t^beta) at any D (exact).
Radial Student (1 + r^2/c)^(-(D+nu)/2): depends on D.
Run: /opt/conda/bin/python3 kernel_profile_shape.py
"""
import json
import numpy as np

T = (2, 3, 5, 10)
rows = []
def log10_ratio_student(t, D, nu):
    m = (D + nu) / 2
    h = 2 ** (1 / m) - 1               # r_half^2 / c
    return -m * np.log10(1 + t * t * h)
for D in (3, 30, 784, 3072):
    row = {"D": D}
    for t in T:
        row[f"gauss_t{t}"] = -t * t * np.log10(2)
        row[f"gengauss4_t{t}"] = -t ** 4 * np.log10(2)
        row[f"student5_t{t}"] = log10_ratio_student(t, D, 5)
    rows.append(row)
    print(D, {k: round(v, 2) for k, v in row.items() if k != "D"})
json.dump(rows, open("kernel_profile_shape.json", "w"), indent=1)
