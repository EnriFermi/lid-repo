"""What breaks when a kernel condition is dropped: one explicit example per condition (CPU).

All examples use query x = 0 and the readout R_dens(eps) = eps phi'(eps)/phi(eps),
phi(eps) = integral K((x-u)/eps) mu(du).

(a) Positivity of the kernel mass on the data directions.  K(z) = z_2^2 exp(-|z|^2/2) in R^2.
    Data on the parabola (t, t^2), tangent line = first axis, where K vanishes. Prediction:
    R_dens -> d + 2 = 3 (wrong). After rotating the data by 0.4 rad, K > 0 on the tangent
    line and R_dens -> 1.
(b) Scale-derivative tail term |z||grad K|.  D = d = 1, K(z) = (2 + sin(z^3)) / (1 + z^2):
    K itself has an integrable O(|z|^-2) tail but z K'(z) grows like |z|. Data: 90% uniform on
    (-0.1, 0.1) plus a 10% atom at distance 1. The density level is fine, the readout is unbounded.
(c) First-moment tail term |z| K.  D = d = 1, Cauchy kernel, data Uniform(0,1), query at the
    end point. R_dens -> 1 but Response and correction diverge like -/+ (4/pi^2) log(1/eps).
(d) Tail decay must beat |z|^-d in every direction.  D = d = 3, product Cauchy kernel,
    data: 90% uniform on the cube [-0.1,0.1]^3 plus a 10% atom at (1,0,0) (differs from the
    query in one coordinate only). The atom is seen along the slowly decaying coordinate ridge
    of the kernel and the readout tends to 2 instead of 3.
(e) Stable noise shape (class K).  D = 2, d = 1, data on the first axis with constant density,
    Gaussian noise with standard deviations eps along the data and eps*(2 + sin(log eps)) across.
    Closed form: R_dens = 1 - cos(log eps)/(2 + sin(log eps)).
(f) Continuity of K on the data directions.  K(z) = 1{z_1 > 0} exp(-|z|^2/2) (jump across a
    hyperplane through the origin). Data on the C^1 curve (0.5 t^2 sin(log|t|), t), |t| < 1,
    whose tangent line at 0 is exactly the jump hyperplane. (A1) holds with a flat tangent, yet
    the readout oscillates.
"""
import json
import numpy as np
from scipy.integrate import quad
from common import curve_readout, log_panel_nodes, gl

out = {}

# ---------------------------------------------------------------- (a)
Ka = lambda z: z[..., 1] ** 2 * np.exp(-0.5 * np.sum(z * z, -1))
# LamK = -z.grad K = (|z|^2 - 2) z_2^2 exp(-|z|^2/2)
La = lambda z: (np.sum(z * z, -1) - 2.0) * z[..., 1] ** 2 * np.exp(-0.5 * np.sum(z * z, -1))
al = 0.4
ROT = np.array([[np.cos(al), -np.sin(al)], [np.sin(al), np.cos(al)]])
u_par = lambda t: np.stack([t, t * t], axis=-1)
u_rot = lambda t: np.stack([t, t * t], axis=-1) @ ROT.T
one = lambda t: np.ones_like(t)
EPS = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5]
out["(a) kernel vanishing on the tangent line"] = {
    "eps": EPS,
    "tangent inside the zero set (prediction 3)": [float(curve_readout(Ka, La, u_par, one, e, sides=(1, -1), s_cut=40.0)[2]) for e in EPS],
    "data rotated by 0.4 rad (prediction 1)": [float(curve_readout(Ka, La, u_rot, one, e, sides=(1, -1), s_cut=40.0)[2]) for e in EPS],
}

# ---------------------------------------------------------------- (b)
Kb = lambda s: (2.0 + np.sin(s ** 3)) / (1.0 + s * s)
dKb = lambda s: 3 * s * s * np.cos(s ** 3) / (1 + s * s) - 2 * s * (2 + np.sin(s ** 3)) / (1 + s * s) ** 2
Lb = lambda s: -s * dKb(s)


def int_K(a):
    # integral_{-a}^{a} K(s) ds = 2*(2 atan(a)) + 2*integral_0^a sin(s^3)/(1+s^2) ds
    val, _ = quad(lambda s: np.sin(s ** 3) / (1 + s * s), 0, min(a, 6.0), limit=2000)
    if a > 6.0:
        # substitute v = s^3: integral sin(v) g(v) dv with g = 1/(3 v^{2/3} (1 + v^{2/3}))
        g = lambda v: 1.0 / (3.0 * v ** (2 / 3) * (1.0 + v ** (2 / 3)))
        tail, _ = quad(g, 216.0, a ** 3, weight="sin", wvar=1.0, limit=20000)
        val += tail
    return 4 * np.arctan(a) + 2 * val


rows = []
for e in [0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001]:
    a = 0.1 / e
    phi_loc = 4.5 * e * int_K(a)                       # 0.9/0.2 * eps * integral_{-a}^{a} K
    # eps d/d eps of the local part: 4.5*eps*(int_K - 2 a K(a))   (boundary term from s = +-a)
    psi_loc = 4.5 * e * (int_K(a) - 2 * a * Kb(a))
    phi_far = 0.1 * Kb(1.0 / e)
    psi_far = 0.1 * Lb(1.0 / e)
    rows.append({"eps": e, "R_dens": float((psi_loc + psi_far) / (phi_loc + phi_far)),
                 "R_dens without the far atom": float(psi_loc / phi_loc),
                 "phi_far/phi_loc (density level)": float(phi_far / phi_loc)})
out["(b) wiggly kernel tail + far atom"] = rows

# ---------------------------------------------------------------- (c)
rows = []
for e in [1e-1, 1e-2, 1e-4, 1e-8, 1e-16]:
    L = 1.0 / e
    A = np.arctan(L)
    EZ = -0.5 * np.log1p(L * L) / A                    # E_{Z ~ posterior} Z, Z = (x - X)/eps <= 0
    Epsi = (1.0 - 1.0 / (1.0 + L * L)) / A             # E_{Z ~ posterior} psi_K(Z), psi_K(z) = -2z/(1+z^2)
    # E[-Z psi(Z)] = E[2 Z^2/(1+Z^2)] = 2*(A - (A/2 + L/(2(1+L^2))))/A ... computed directly:
    dens = 2.0 * (0.5 * A - 0.5 * L / (1 + L * L)) / A
    corr = -EZ * Epsi
    rows.append({"eps": e, "R_dens": float(dens), "correction": float(corr),
                 "Response": float(dens - corr), "(4/pi^2) log(1/eps)": float(4 / np.pi ** 2 * np.log(L))})
out["(c) Cauchy noise, end point of a segment, D=d=1"] = rows

# ---------------------------------------------------------------- (d)
k1 = lambda s: 1.0 / (np.pi * (1.0 + s * s))
lam1 = lambda s: 2.0 * s * s / (np.pi * (1.0 + s * s) ** 2)   # -s k1'(s)
rows = []
for e in [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7]:
    a = 0.1 / e
    I0 = e * (2 / np.pi) * np.arctan(a)                       # integral_{-0.1}^{0.1} k1(t/eps) dt
    # eps d/d eps I0 = I0 - 0.2 * k1(a)   (boundary term)
    dI0 = I0 - 0.2 * k1(a)
    phi_loc = 0.9 / 0.008 * I0 ** 3
    psi_loc = 0.9 / 0.008 * 3 * I0 ** 2 * dI0
    phi_far = 0.1 * k1(1.0 / e) * k1(0.0) ** 2
    psi_far = 0.1 * lam1(1.0 / e) * k1(0.0) ** 2
    rows.append({"eps": e, "R_dens": float((psi_loc + psi_far) / (phi_loc + phi_far)),
                 "R_dens without the far atom": float(psi_loc / phi_loc)})
out["(d) product Cauchy, D=d=3, axis-aligned far atom"] = rows

# ---------------------------------------------------------------- (e)
le = np.linspace(-20, -10, 2001)
Re = 1.0 - np.cos(le) / (2.0 + np.sin(le))
out["(e) oscillating width ratio (closed form)"] = {"min": float(Re.min()), "max": float(Re.max())}

# ---------------------------------------------------------------- (f)
xg, wg = gl(24)


def half_space_readout(e):
    # visible data: sin(log|t|) < 0 (then z_1 = -u_1/eps > 0), i.e. log|t| in (-pi, 0) + 2 pi k
    num = den = 0.0
    kmin = int(np.floor((np.log(e) - 40.0) / (2 * np.pi))) - 1
    for k in range(kmin, 1):
        lo, hi = -np.pi + 2 * np.pi * k, 2 * np.pi * k
        if lo > np.log(40 * e) or hi > 0.0 + 1e-12:
            if lo > np.log(40 * e):
                continue
        hi = min(hi, 0.0)
        # sub-panels in w = log t
        edges = np.linspace(lo, hi, 9)
        for a_, b_ in zip(edges[:-1], edges[1:]):
            w = 0.5 * (a_ + b_) + 0.5 * (b_ - a_) * xg
            t = np.exp(w)
            u1 = 0.5 * t * t * np.sin(w)
            r2 = (t * t + u1 * u1) / (e * e)
            g = np.exp(-0.5 * r2) * t * 0.5 * (b_ - a_) * wg
            den += 2 * np.sum(g)          # both signs of t give the same contribution
            num += 2 * np.sum(r2 * g)
    return num / den


les = np.linspace(np.log(1e-3) - 4 * np.pi, np.log(1e-3), 241)
Rf = np.array([half_space_readout(np.exp(v)) for v in les])
out["(f) jump of K along the tangent line"] = {"R_dens min": float(Rf.min()), "R_dens max": float(Rf.max())}

print(json.dumps(out, indent=1))
with open("ex6_results.json", "w") as f:
    json.dump(out, f, indent=1)
