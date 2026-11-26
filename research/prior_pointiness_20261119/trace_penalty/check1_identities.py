"""Check 1: (a) the sample targets are conditionally unbiased; (b) which combined losses are minimised by the true
posterior mean q, along four one-parameter perturbation families q_a = q + a g with a 'wrong Jacobian'.
Exact posterior (atoms); population losses by Monte Carlo with common random numbers.  CPU, float64."""
import json, math, sys, time, torch
from torch.func import jvp, jacrev
from toy import *
torch.set_num_threads(6); torch.manual_seed(0)
out = {}


def report(*a):
    print(*a, flush=True)

# ---------------------------------------------------------------- (a) identities at fixed y (exact sums over atoms)
report('== (a) identities at fixed y: autograd Jacobian of q vs posterior moments (exact sums, no Monte Carlo)')
for name, X, lam in [('skew5 D=2', skew_atoms(), 0.7), ('circle D=6', curve_atoms(2000, 6), 0.1), ('knot D=8', curve_atoms(4000, 8, 'knot'), 0.05)]:
    D = X.shape[1]; g = torch.Generator().manual_seed(1)
    x0 = X[torch.randint(len(X), (4,), generator=g)]
    worst = dict(tweedie=0., scalar=0., vector=0., uncentered=0., trace=0.)
    for y in x0 + lam*torch.randn(4, D, generator=g, dtype=f64):
        J = jacrev(lambda u: q_exact(X, u[None], lam)[0])(y)
        C = cov_over_lam2(X, y, lam)
        w = post_w(X, y[None], lam)[0]; q = w@X
        zeta = (X - q)/lam                      # (x - q)/lam for every atom
        zz = (X - y)/lam                        # (x - y)/lam = -z for every atom
        v = torch.randn(D, generator=g, dtype=f64)
        worst['tweedie'] = max(worst['tweedie'], float((J - C).abs().max()))
        worst['scalar'] = max(worst['scalar'], abs(float(w@(zeta@v)**2 - v@J@v)))
        worst['vector'] = max(worst['vector'], float((((zeta@v)[:, None]*zeta*w[:, None]).sum(0) - J@v).abs().max()))
        worst['uncentered'] = max(worst['uncentered'], abs(float(w@(zz@v)**2 - (v@J@v + (v@(y - q))**2/lam**2))))
        worst['trace'] = max(worst['trace'], abs(float(w@(zeta**2).sum(1) - torch.trace(J))))
    report(f'  {name:11s} lam={lam}: max abs deviation', {k: f'{v:.1e}' for k, v in worst.items()})
    out[f'identities/{name}'] = worst

# ---------------------------------------------------------------- (b) losses along perturbation families
def make_families(X, lam, D, kfreq=6.0):
    mean = X.mean(0)
    u = torch.zeros(D, dtype=f64); u[-1] = 1.0                       # a direction normal to the curve's plane
    w2 = torch.zeros(D, dtype=f64); w2[-2] = 1.0
    q0 = lambda y: q_exact(X, y, lam)
    fam = {
        # high-frequency ripple along a normal direction: |g| ~ lam/k (tiny MSE), dg/dy = cos(.) u u^T (trace error a*cos)
        'ripple': lambda y: (lam/kfreq)*torch.sin(kfreq*(y@u)/lam)[:, None]*u,
        # global shrink of the Jacobian: J_a = (1 - a) J
        'shrink': lambda y: -(q0(y) - mean),
        # trace-free ripple (off-diagonal Jacobian error, symmetric part non-zero): trace of the perturbation is zero
        'rotate': lambda y: (lam/kfreq)*(torch.sin(kfreq*(y@u)/lam)[:, None]*w2 - torch.sin(kfreq*(y@w2)/lam)[:, None]*u),
        # error localised at the centre of the noise shell (near clean points): g = (y - q) exp(-|y - q|^2 / (2 (0.6 lam)^2))
        'centre': lambda y: (y - q0(y))*torch.exp(-((y - q0(y))**2).sum(-1, keepdim=True)/(2*(0.6*lam)**2)),
    }
    return q0, fam


def losses(X, lam, fam_g, a, x, z, v, v2, chunk=20000):
    """per-sample losses for q_a = q + a g, and the same with frozen (a = 0) targets."""
    acc = {}
    for s in range(0, len(x), chunk):
        xs, zs, vs, v2s = x[s:s+chunk], z[s:s+chunk], v[s:s+chunk], v2[s:s+chunk]
        y = xs + lam*zs
        qa = lambda yy: q_exact(X, yy, lam) + a*fam_g(yy)
        with torch.no_grad():
            q_a, Jv = jvp(qa, (y,), (vs,)); _, Jv2 = jvp(qa, (y,), (v2s,))
            q_0 = q_exact(X, y, lam)
            vJv = (vs*Jv).sum(-1); vJv2 = (v2s*Jv2).sum(-1)
            zeta_a = (xs - q_a)/lam; zeta_0 = (xs - q_0)/lam
            r = {}
            r['FM'] = ((q_a - xs)**2).sum(-1)/lam**2
            for tag, ze in (('self', zeta_a), ('frozen', zeta_0)):
                zv = (ze*vs).sum(-1)
                r[f'S_{tag}'] = (vJv - zv**2)**2                                  # scalar per-probe (Lu et al. trace form)
                r[f'V_{tag}'] = ((Jv - zv[:, None]*ze)**2).sum(-1)                # vector per-probe (Frobenius form)
                n2 = (ze**2).sum(-1)
                r[f'naive_{tag}'] = (vJv - n2)**2                                 # Hutchinson estimate inside a square
                r[f'twoprobe_{tag}'] = (vJv - n2)*(vJv2 - n2)                     # two independent probes
            r['U'] = (vJv + ((vs*(y - q_a)).sum(-1)/lam)**2 - (zs*vs).sum(-1)**2)**2   # uncentered proper loss, no stop-gradient
        for k, val in r.items():
            acc.setdefault(k, []).append(val)
    return {k: torch.cat(vv) for k, vv in acc.items()}


A_GRID = [-0.3, -0.1, -0.03, 0.0, 0.03, 0.1, 0.3]
MODE = sys.argv[1] if len(sys.argv) > 1 else 'main'      # 'skew_big': only the skewed toy, 2e6 samples, another seed
CASES = [('circle D=6', curve_atoms(2000, 6), 0.1, 100_000), ('skew5 D=4', skew_atoms(D=4), 0.7, 200_000)] if MODE == 'main' else \
        [('skew5 D=4', skew_atoms(D=4), 0.7, 2_000_000)]
for name, X, lam, N in CASES:
    D = X.shape[1]; g = torch.Generator().manual_seed(2 if MODE == 'main' else 7)
    x = X[torch.randint(len(X), (N,), generator=g)]
    z = torch.randn(N, D, generator=g, dtype=f64); v = torch.randn(N, D, generator=g, dtype=f64); v2 = torch.randn(N, D, generator=g, dtype=f64)
    q0, fam = make_families(X, lam, D)
    report(f'\n== (b) {name}, lam={lam}, N={N}: mean loss(a) - mean loss(0), paired; standard error in brackets')
    base = losses(X, lam, fam['shrink'], 0.0, x, z, v, v2)
    report('  loss values at the true q:', {k: f'{float(t.mean()):.4f} (per-sample std {float(t.std()):.2f})' for k, t in base.items() if not k.endswith('_self')})
    out[f'{name}/base'] = {k: [float(t.mean()), float(t.std())] for k, t in base.items()}
    for fname, gfun in fam.items():
        t0 = time.time(); tab = {}
        for a in A_GRID:
            if a == 0.0: continue
            L = losses(X, lam, gfun, a, x, z, v, v2)
            tab[a] = {k: (float((L[k] - base[k]).mean()), float((L[k] - base[k]).std()/math.sqrt(N))) for k in L}
        report(f'  family {fname} ({time.time()-t0:.0f}s)')
        keys = ['FM', 'S_frozen', 'V_frozen', 'U', 'naive_frozen', 'twoprobe_frozen', 'S_self', 'V_self']
        report('    a      ' + ''.join(f'{k:>22s}' for k in keys))
        for a in A_GRID:
            if a == 0.0: continue
            report(f'    {a:+.2f}  ' + ''.join(f'{tab[a][k][0]:+13.5f}[{tab[a][k][1]:.5f}]'.rjust(22) for k in keys))
        # slope at 0 (central difference at a = +-0.03) in units of its standard error, and the quadratic-fit minimiser
        summ = {}
        for k in keys:
            dp, dm = tab[0.03][k], tab[-0.03][k]
            slope = (dp[0] - dm[0])/0.06; se = math.hypot(dp[1], dm[1])/0.06
            curv = (dp[0] + dm[0])/0.03**2
            # samples needed so that the minimiser of the empirical loss along this family is within +-0.1 of the truth (1 s.d.)
            summ[k] = dict(slope=slope, slope_se=se, curvature=curv, argmin=(-slope/curv if curv > 0 else float('nan')),
                           n_for_a_pm_0p1=(se**2*N/(curv*0.1)**2 if curv > 0 else float('nan')))
        report('    slope at a=0 / s.e. | argmin of the quadratic fit:')
        report('      ' + '  '.join(f"{k}: {summ[k]['slope']/summ[k]['slope_se']:+.1f}se | {summ[k]['argmin']:+.4f}" for k in keys))
        report('    samples needed to locate the minimiser within +-0.1: ' + '  '.join(f"{k}: {summ[k]['n_for_a_pm_0p1']:.3g}" for k in keys))
        out[f'{name}/{fname}'] = dict(table={str(a): tab[a] for a in tab}, summary=summ)
        # detectability: excess loss at a = 0.3 over the per-sample std at the truth
        det = {k.replace('_frozen', ''): tab[0.3][k][0]/float(base[k].std()) for k in ('FM', 'S_frozen', 'V_frozen', 'U')}
        report('    excess loss at a=+0.3 in units of the per-sample loss std at the truth:', {k: f'{v:.4f}' for k, v in det.items()})
        out[f'{name}/{fname}']['detectability_a0.3'] = det
        # what the perturbation does to the trace: on-shell rms and at clean points
        with torch.no_grad():
            yc = x[:2000]; ysh = yc + lam*z[:2000]
            trc = torch.stack([torch.trace(jacrev(lambda u: gfun(u[None])[0])(yy)) for yy in yc[:300]])
            trs = torch.stack([torch.trace(jacrev(lambda u: gfun(u[None])[0])(yy)) for yy in ysh[:300]])
        report(f'    trace of dg/dy: clean points mean {float(trc.mean()):+.3f} rms {float(trc.square().mean().sqrt()):.3f}; '
               f'on-shell mean {float(trs.mean()):+.3f} rms {float(trs.square().mean().sqrt()):.3f}')
        out[f'{name}/{fname}']['trace_of_dg'] = dict(clean_mean=float(trc.mean()), clean_rms=float(trc.square().mean().sqrt()),
                                                     shell_mean=float(trs.mean()), shell_rms=float(trs.square().mean().sqrt()))

from pathlib import Path
json.dump(out, open(Path(__file__).resolve().parent/('check1_identities.json' if MODE == 'main' else 'check1b_skew_big.json'), 'w'), indent=1)
