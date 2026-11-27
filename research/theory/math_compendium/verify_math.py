"""Independent finite-mixture, quadrature, and derivative checks; no training."""
from pathlib import Path
import itertools
import json
import numpy as np
from scipy.integrate import quad
from scipy.special import gammaln, ive, logsumexp, ndtr

ROOT = Path(__file__).resolve().parent
(ROOT/"verification").mkdir(exist_ok=True)
(ROOT/"figures").mkdir(exist_ok=True)
RESULTS = []


def check(name, actual, expected, atol=2e-7, rtol=2e-7):
    a, b = np.asarray(actual), np.asarray(expected)
    gap = float(np.max(np.abs(a - b)))
    ok = bool(np.allclose(a, b, atol=atol, rtol=rtol))
    RESULTS.append({"name": name, "max_absolute_gap": gap, "passed": ok})
    if not ok:
        raise AssertionError((name, actual, expected, gap))


def jac(fun, x, h=2e-5):
    return np.column_stack([(fun(x+h*e)-fun(x-h*e))/(2*h) for e in np.eye(len(x))])


def dlog(fun, scale, h=2e-5):
    return (fun(scale*np.exp(h))-fun(scale*np.exp(-h)))/(2*h)


atoms = np.array([[-1., .2, .4], [.4, -.9, .1], [1.4, .5, -.6], [-.2, 1.3, .8]])
weights = np.array([.1, .2, .3, .4])
D = atoms.shape[1]


def mixture(x, scale, df=None):
    v = x-atoms
    r2 = np.sum(v*v, axis=1)
    if df is None:
        logk = -.5*D*np.log(2*np.pi*scale**2)-r2/(2*scale**2)
        ks = -v/scale**2
        integrand = r2/scale**2
    else:
        A, k = (df-2)*scale**2, D+df
        logk = (gammaln(k/2)-gammaln(df/2)-D/2*np.log(np.pi)
                +df/2*np.log(A)-k/2*np.log(A+r2))
        ks = -k*v/(A+r2)[:, None]
        integrand = k*r2/(A+r2)
    logp = logsumexp(np.log(weights)+logk)
    post = np.exp(np.log(weights)+logk-logp)
    b = post@atoms
    return {"logp": logp, "b": b, "score": post@ks,
            "cov": (atoms-b).T@((atoms-b)*post[:, None]),
            "jb": (atoms-b).T@(ks*post[:, None]), "full": post@integrand}


queries = [np.array([.2, -.1, .3]), np.array([1.1, .2, -.2])]
for df in [None, 5., 11.]:
    for lam in [.4, 1.2]:
        for qi, x in enumerate(queries):
            m = mixture(x, lam, df)
            name = "mixture_df%s_lam%s_q%s" % (df, lam, qi)
            jb = jac(lambda r: mixture(r, lam, df)["b"], x)
            check(name+"_jacobian", jb, m["jb"])
            check(name+"_slope", D+dlog(lambda l: mixture(x, l, df)["logp"], lam),
                  m["full"])
            check(name+"_decomposition",
                  np.trace(jb)+(m["b"]-x)@m["score"], m["full"])
            if df is None:
                check(name+"_tweedie", m["b"], x+lam**2*m["score"])
                check(name+"_covariance", jb, m["cov"]/lam**2)
                ds = np.trace(jac(lambda r: mixture(r, lam)["score"], x))
                check(name+"_flipd", D+lam**2*(ds+m["score"]@m["score"]), m["full"])
            else:
                e = x-m["b"]
                A = (df-2)*lam**2
                h = e@e/A
                ba = dlog(lambda l: mixture(x, l, df)["b"], lam)
                full = (np.trace(jb)+(D+df)*h+e@ba/A)/(1+h)
                check(name+"_student_full", full, m["full"])

for lam in [.3, 1.1]:
    x = queries[0]
    canonical = mixture(x, lam)
    schedules = [
        ("rf", 1/(1+lam), lam/(1+lam), 1+lam, -(1+lam)**2/lam),
        ("trig", 1/np.sqrt(1+lam**2), lam/np.sqrt(1+lam**2),
         np.pi*lam/2, -np.pi*(1+lam**2)/(2*lam)),
        ("lognoise", 1., lam, 0., 1.)]
    for name, alpha, beta, a, kappa in schedules:
        y = alpha*x
        def velocity(yy):
            r = yy/alpha
            return a*yy+beta*kappa*(r-mixture(r, lam)["b"])/lam
        vv = velocity(y)
        jv = jac(velocity, y)
        response = D+(D*a-np.trace(jv))/kappa
        full = response+np.sum((vv-a*y)**2)/(beta*kappa)**2
        check(name+"_posterior_%s" % lam, x+(a*y-vv)/(alpha*kappa), canonical["b"])
        check(name+"_response_%s" % lam, response, np.trace(canonical["jb"]))
        check(name+"_full_%s" % lam, full, canonical["full"])
        check(name+"_score_%s" % lam,
              (a*y-vv)/(beta**2*kappa), canonical["score"]/alpha)
        risk = alpha**2*kappa**2*np.trace(canonical["cov"])
        check(name+"_risk_%s" % lam, risk/(beta*kappa)**2, response)

gamma, tau, x = 2., .12, queries[1]
lam = np.sqrt(gamma*tau)
m = mixture(x, lam)
drift = lambda r: gamma*mixture(r, lam)["score"]
sb_r = D+tau*np.trace(jac(drift, x))
sb_f = sb_r+tau/gamma*np.sum(drift(x)**2)
check("sb_posterior", x+tau*drift(x), m["b"])
check("sb_response", sb_r, np.trace(m["jb"]))
check("sb_full", sb_f, m["full"])
check("sb_potential_slope", D+dlog(lambda l: mixture(x, l)["logp"], lam), sb_f)

a, step = -.4, .05
kk = np.arange(-2, 3)
ell = lambda aa: aa**3+2*aa**2-.3*aa
slope = np.sum(kk*ell(a+kk*step))/(10*step)
check("ols5_cubic_bias", slope-(3*a*a+4*a-.3), 17/30*step**2*6, atol=1e-12)
eps, r = .3, np.array([.4, .2])
logp = lambda e: -np.log(2*np.pi)-np.log(e)-.5*(r[0]**2+(r[1]/e)**2)
check("nf_fixed_score_term", 2+dlog(logp, eps), 1+(r[1]/eps)**2)
check("nf_material_trace", 2-1, 1, atol=0)
check("nf_wrong_scale", 2-2, 0, atol=0)
J, eta = np.diag([2., 1e-6]), 1e-3
soft = J@J.T@np.linalg.inv(J@J.T+eta**2*np.eye(2))
check("nf_soft_projector", soft, np.diag([1., 0.]), atol=2e-6)

phi = lambda t: np.exp(-t*t/2)/np.sqrt(2*np.pi)
halfmean = quad(lambda t: 2*t*phi(t), 0, np.inf)[0]
halfsecond = quad(lambda t: 2*t*t*phi(t), 0, np.inf)[0]
check("half_normal_mean", halfmean, np.sqrt(2/np.pi), atol=1e-10)
check("boundary_response", halfsecond-halfmean**2, 1-2/np.pi, atol=1e-10)
check("boundary_full", halfsecond, 1., atol=1e-10)
curvature = []
for noise in [.08, .04, .02]:
    k = 1/noise**2
    full = 2*k*(1-ive(1, k)/ive(0, k))
    curvature.append((full-1)/noise**2)
check("circle_second_order", curvature[-1], .25, atol=.001, rtol=0)

A = np.array([[1., .3, -.2, .7], [-.5, 2., .4, -.1],
              [.6, .2, -.7, .3], [.9, -.1, .2, 1.1]])
S = (A+A.T)/2
probes = np.array(list(itertools.product([-1., 1.], repeat=4)))
quadforms = np.einsum("bi,ij,bj->b", probes, A, probes)
check("rademacher_mean", quadforms.mean(), np.trace(A), atol=1e-12)
check("rademacher_variance", quadforms.var(),
      2*(np.sum(S*S)-np.sum(np.diag(S)**2)), atol=1e-12)
rng = np.random.default_rng(19092026)
gp = rng.normal(size=(250000, 4))
gq = np.einsum("bi,ij,bj->b", gp, A, gp)
check("gaussian_trace_variance_mc", gq.var(), 2*np.sum(S*S), atol=0, rtol=.015)
latent, noise = rng.normal(size=(200000, 2)), rng.normal(size=(200000, 3))
observed = np.column_stack([latent, np.zeros(len(latent))])+.7*noise
shrink = 1/(1+.7**2)
post = observed.copy()
post[:, :2] *= shrink
post[:, 2] = 0
full = 2*shrink+np.sum((post-observed)**2, axis=1)/.7**2
check("noisy_query_average_ambient", full.mean(), 3., atol=.015, rtol=0)

out = {"passed": all(r["passed"] for r in RESULTS), "check_count": len(RESULTS),
       "checks": RESULTS, "circle_coefficients": curvature,
       "scope": "Analytic identities only; no learned checkpoints or new research experiments."}
(ROOT/"verification/math_checks.json").write_text(json.dumps(out, indent=2)+"\n")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})
agrid = np.linspace(0, 4, 500)
mills = np.exp(-agrid*agrid/2)/np.sqrt(2*np.pi)/ndtr(agrid)
fig, ax = plt.subplots(figsize=(7.2, 3.5), constrained_layout=True)
ax.plot(agrid, 1-agrid*mills-mills**2, label="Response", lw=2, color="#156c9c")
ax.plot(agrid, mills**2, label="Correction", lw=2, color="#c47d22")
ax.plot(agrid, 1-agrid*mills, label="Full", lw=2, color="#188064")
ax.axhline(1, color=".65", lw=1, linestyle="--")
ax.scatter([0, 0], [1-2/np.pi, 2/np.pi], s=25, color=["#156c9c", "#c47d22"])
ax.set(xlabel="Distance to the boundary / noise scale", ylabel="Estimator value",
       ylim=(-.04, 1.06), xlim=(0, 4))
ax.legend(loc="lower right", frameon=False)
ax.grid(alpha=.15)
fig.savefig(ROOT/"figures/boundary_profile.pdf")
plt.close(fig)
L = np.geomspace(1, 512, 100)
fig, ax = plt.subplots(figsize=(7.2, 3.2), constrained_layout=True)
ax.loglog(L, np.sqrt(2*2/L), lw=2, label="Direct tangent trace: d = 2")
ax.loglog(L, np.sqrt(2*98/L), lw=2, label="Normal subtraction: D - d = 98")
ax.set(xlabel="Number of Gaussian probes L", ylabel="Standard error")
ax.legend(frameon=False)
ax.grid(alpha=.2, which="both")
fig.savefig(ROOT/"figures/trace_variance.pdf")
plt.close(fig)
print("PASS:", len(RESULTS), "checks; two analytic figures generated.")
