"""Can the data condition be probed from samples?  A small CPU experiment (fixed seed).

Three data laws in R^2, all with numerical local dimension 1 at the query x = 0:
  S: smooth curve.  X = Rot(0.4 rad)(T, T^2), T ~ Uniform(-1, 1).         (condition holds)
  A: log-periodic density on a half-line (paper's counterexample).
     X = (T, 0), T with density (4/5)(1 + 0.5 cos(log t)) on (0,1).        (mass oscillates)
  B: bounded spiral.  X = T (cos th, sin th), th = 1.2 sin(log T), T ~ Uniform(0,1).
     Ball mass is exactly r, but the direction oscillates.                 (shape oscillates)
From n i.i.d. samples of each law we take the k nearest neighbours of x for a grid of k and
compute three statistics that need no model:
  hill(k)   = 1 / mean_{i<=k} log(r_(k+1)/r_(i))          (Hill / Levina-Bickel estimate; r_(i) is
              the i-th smallest distance to x).  Under regular variation of the ball mass with
              index d it stabilises at d as k grows with k/n -> 0.
  axis(k)   = angle (degrees, modulo 180) of the leading eigenvector of the second-moment matrix
              sum_i (X_i - x)(X_i - x)^T over the k nearest neighbours.
  split(k)  = difference (degrees) between that angle computed from the inner half (ranks
              1..k/2) and from the outer half (ranks k/2+1..k).  Under zoom invariance the
              direction law does not depend on the relative radius, so split(k) -> 0.
"""
import json
import numpy as np

rng = np.random.default_rng(20261119)
n = 4_000_000


def sample_S():
    t = rng.uniform(-1, 1, n)
    c, s = np.cos(0.4), np.sin(0.4)
    return np.stack([c * t - s * t * t, s * t + c * t * t], axis=1)


def sample_A():
    out = np.empty(0)
    while out.size < n:
        t = rng.uniform(0, 1, 2 * n)
        acc = rng.uniform(0, 1.5, 2 * n) < 1 + 0.5 * np.cos(np.log(t))
        out = np.concatenate([out, t[acc]])
    t = out[:n]
    return np.stack([t, np.zeros(n)], axis=1)


def sample_B():
    t = rng.uniform(0, 1, n)
    th = 1.2 * np.sin(np.log(t))
    return np.stack([t * np.cos(th), t * np.sin(th)], axis=1)


def axis_angle(P):
    C = P.T @ P
    w, V = np.linalg.eigh(C)
    v = V[:, -1]
    return np.degrees(np.arctan2(v[1], v[0])) % 180.0


def angdiff(a, b):
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


ks = [100, 300, 1000, 3000, 10000, 30000, 100000, 300000]
out = {"n": n, "k": ks}
for name, sampler in [("S smooth curve", sample_S), ("A log-periodic mass", sample_A),
                      ("B spiral", sample_B)]:
    X = sampler()
    r = np.sqrt(np.sum(X * X, axis=1))
    order = np.argsort(r)
    rs, Xs = r[order], X[order]
    rows = []
    for k in ks:
        hill = 1.0 / np.mean(np.log(rs[k] / rs[:k]))
        ax = axis_angle(Xs[:k])
        sp = angdiff(axis_angle(Xs[: k // 2]), axis_angle(Xs[k // 2: k]))
        rows.append({"k": k, "radius r_(k)": float(rs[k]), "hill": float(hill),
                     "axis_deg": float(ax), "split_deg": float(sp)})
    out[name] = rows
    print(name)
    for row in rows:
        print("   k=%7d r=%.2e hill=%.3f axis=%7.2f split=%6.2f" % (row["k"], row["radius r_(k)"], row["hill"], row["axis_deg"], row["split_deg"]))
with open("ex8_results.json", "w") as f:
    json.dump(out, f, indent=1)
