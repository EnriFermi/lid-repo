"""Check 2: small CPU training comparison on a closed curve (d = 1) in R^12 with an exact posterior reference.
Denoiser q = y + lam * N(y, ln lam), FM loss ||q - x||^2 / lam^2, lam log-uniform on [0.02, 1], fresh data every step.
Variants (argument 1):  fm | S | S_ivw | V | S_fd | U | naive | T2   (see DESIGN.md).
Arguments: variant [steps=4000] [seeds=3] [output suffix].
A separate small 'Response head' r(y, ln lam) is always trained on the detached target ||x - q||^2/lam^2; it does not
influence the denoiser.  Evaluation against the exact posterior (16384 atoms on the curve) at 512 clean test points."""
import json, math, sys, time
from pathlib import Path
import torch, torch.nn as nn
from torch.func import jvp, jacfwd, vmap, functional_call
from toy import curve_points, curve_atoms, moments, f64
HERE = Path(__file__).resolve().parent
variant = sys.argv[1]; STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
NSEEDS = int(sys.argv[3]) if len(sys.argv) > 3 else 3; SUFFIX = sys.argv[4] if len(sys.argv) > 4 else ''
torch.set_num_threads(2)
D, KIND, B = 12, 'knot', 1024
LMIN, LMAX = 0.02, 1.0
MU = dict(fm=0.0, S=0.1, S_ivw=1.0, V=0.2, S_fd=0.1, U=0.1, naive=0.1, T2=0.1)[variant]
LAMS = [0.02, 0.05, 0.1, 0.2, 0.5]


class Net(nn.Module):
    def __init__(s, din, dout, width):
        super().__init__()
        s.f = nn.Sequential(nn.Linear(din + 5, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, dout))

    def forward(s, y, loglam):
        u = (loglam - math.log(LMIN))/(math.log(LMAX) - math.log(LMIN))        # in [0, 1]
        c = torch.stack([u, torch.sin(math.pi*u), torch.cos(math.pi*u), torch.sin(2*math.pi*u), torch.cos(2*math.pi*u)], -1)
        return s.f(torch.cat([y, c], -1))


def qfun(net, y, loglam):
    return y + loglam.exp()[..., None]*net(y, loglam)


def run(seed):
    torch.manual_seed(seed)
    net = Net(D, D, 256); head = Net(D, 1, 128)
    opt = torch.optim.Adam(list(net.parameters()) + list(head.parameters()), 2e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=STEPS, pct_start=0.05)
    t0 = time.time()
    for step in range(STEPS):
        x = curve_points(2*math.pi*torch.rand(B), D, KIND)
        loglam = math.log(LMIN) + (math.log(LMAX) - math.log(LMIN))*torch.rand(B); lam = loglam.exp()[:, None]
        z = torch.randn(B, D); v = torch.randn(B, D); y = x + lam*z
        if variant in ('fm', 'S_fd'):
            q = qfun(net, y, loglam)
        else:
            q, Jv = jvp(lambda u: qfun(net, u, loglam), (y,), (v,))
        fm = ((q - x)**2).sum(1)/lam[:, 0]**2
        zeta = ((x - q)/lam).detach()                                         # stop-gradient target ingredient
        zv = (zeta*v).sum(1)
        if variant == 'fm':
            pen = torch.zeros(())
        elif variant == 'S':
            pen = ((v*Jv).sum(1) - zv**2)**2
        elif variant == 'S_ivw':
            m = (v*Jv).sum(1)
            pen = (m - zv**2)**2/(2*m.detach()**2 + 0.5)
        elif variant == 'V':
            pen = ((Jv - zv[:, None]*zeta)**2).sum(1)
        elif variant == 'S_fd':
            h = 0.1*lam
            m = (v*(qfun(net, y + h*v, loglam) - q)/h).sum(1)
            pen = (m - zv**2)**2
        elif variant == 'U':
            pen = ((v*Jv).sum(1) + ((v*(y - q)).sum(1)/lam[:, 0])**2 - (z*v).sum(1)**2)**2
        elif variant == 'naive':
            pen = ((v*Jv).sum(1) - (zeta**2).sum(1))**2
        elif variant == 'T2':                                                  # trace-only, two independent probes (unbiased square)
            v2 = torch.randn(B, D); _, Jv2 = jvp(lambda u: qfun(net, u, loglam), (y,), (v2,))
            n2 = (zeta**2).sum(1)
            pen = ((v*Jv).sum(1) - n2)*((v2*Jv2).sum(1) - n2)
        r = head(y, loglam)[:, 0]
        hl = (r - (zeta**2).sum(1))**2
        loss = (fm + MU*pen + hl).mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 20.0); opt.step(); sched.step()
    train_s = time.time() - t0
    return net, head, train_s


@torch.no_grad()
def evaluate(net, head, seed):
    g = torch.Generator().manual_seed(1234)                                  # the same test points/noise for all runs
    X = curve_atoms(16384, D, KIND)
    x0 = curve_points(2*math.pi*torch.rand(512, generator=g, dtype=f64), D, KIND)
    net64, head64 = net.double(), head.double()
    res = {}
    for lam in LAMS:
        ll = torch.full((512,), math.log(lam), dtype=f64)
        z = torch.randn(512, D, generator=g, dtype=f64); ysh = x0 + lam*z
        single = lambda yy, l: qfun(net64, yy[None], l[None])[0]
        jac = vmap(jacfwd(single))
        out = {}
        for tag, y in (('clean', x0), ('shell', ysh)):
            qe, tre, fulle = moments(X, y, lam)
            qm = qfun(net64, y, ll); trm = jac(y, ll).diagonal(dim1=1, dim2=2).sum(1)
            fullm = trm + ((qm - y)**2).sum(1)/lam**2
            hm = head64(y, ll)[:, 0]
            out[tag] = dict(exact_trace=float(tre.mean()), model_trace=float(trm.mean()), trace_mae=float((trm - tre).abs().mean()),
                            exact_full=float(fulle.mean()), full_mae=float((fullm - fulle).abs().mean()),
                            head=float(hm.mean()), head_mae=float((hm - tre).abs().mean()),
                            q_err=float((((qm - qe)**2).sum(1)/lam**2).mean()))
        # Jacobian-free 'Stein' readout: mean_k z_k . (q(x0 + lam z_k) - x0)/lam, K = 32, vs the exact shell-average trace
        K = 32; zz = torch.randn(K, 512, D, generator=g, dtype=f64)
        st, ex = torch.zeros(512, dtype=f64), torch.zeros(512, dtype=f64)
        for k in range(K):
            yk = x0 + lam*zz[k]
            st += (zz[k]*(qfun(net64, yk, ll) - x0)).sum(1)/lam/K
            ex += moments(X, yk, lam)[1]/K
        out['stein'] = dict(value=float(st.mean()), exact_shell_avg_trace=float(ex.mean()), mae_vs_exact_shell_avg=float((st - ex).abs().mean()),
                            mae_vs_d=float((st - 1).abs().mean()))
        res[str(lam)] = out
    net.float(); head.float()
    return res


all_res = {}
for seed in range(NSEEDS):
    net, head, ts = run(seed)
    r = evaluate(net, head, seed); r['train_seconds'] = ts
    all_res[f'seed{seed}'] = r
    print(f'{variant} seed {seed}: {ts:.0f}s train ({1e3*ts/STEPS:.1f} ms/step)', flush=True)
    for lam in LAMS:
        o = r[str(lam)]
        print(f"   lam {lam:5.2f} | clean: trace exact {o['clean']['exact_trace']:.3f} model {o['clean']['model_trace']:.3f} MAE {o['clean']['trace_mae']:.3f}"
              f" full MAE {o['clean']['full_mae']:.3f} head MAE {o['clean']['head_mae']:.3f} | shell: trace exact {o['shell']['exact_trace']:.3f} "
              f"MAE {o['shell']['trace_mae']:.3f} head MAE {o['shell']['head_mae']:.3f} q_err {o['shell']['q_err']:.4f} | "
              f"stein {o['stein']['value']:.3f} (exact shell-avg {o['stein']['exact_shell_avg_trace']:.3f}, MAE {o['stein']['mae_vs_exact_shell_avg']:.3f})", flush=True)
json.dump(all_res, open(HERE/f'check2_{variant}{SUFFIX}.json', 'w'), indent=1)
