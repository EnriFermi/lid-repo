"""Check 3: what torch.func supports for the trace penalties and what they cost, CPU only.
(1) the repo's D = 30 MLP (PointResidualCore, 2.7M parameters, batch 4096): wall time of one optimisation step for
    FM only / + per-probe penalty by forward-mode JVP (primal shared) / + finite differences / + double backward;
(2) the same step functions under torch.compile;  (3) forward-mode JVP + backward through U-Net / DiT style ops
    (Conv2d, GroupNorm, SiLU, up/down-sampling, scaled_dot_product_attention, LayerNorm) on a tiny image model.
Timings are CPU timings (GPUs are busy): the pass counts are exact, the ratios are indicative only."""
import json, sys, time, math
from pathlib import Path
import torch, torch.nn as nn, torch.nn.functional as Fn
from torch.func import jvp, functional_call
sys.path.insert(0, '/home/coder/project/lid-repo')
from models.point_residual_field import PointResidualCore
torch.set_num_threads(8); torch.manual_seed(0)
HERE = Path(__file__).resolve().parent; out = {}


def P(*a):
    print(*a, flush=True)


def batch(B, D):
    x = torch.randn(B, D); z = torch.randn(B, D); v = torch.randn(B, D)
    loglam = math.log(1e-5) + (0 - math.log(1e-5))*torch.rand(B); lam = loglam.exp()
    return x, z, v, lam, 999*(loglam - math.log(1e-5))/(0 - math.log(1e-5))


# all variants use the residual parametrisation q = y + F(y, c); the per-probe quantity is v^T J v = |v|^2 + v . (dF/dy v)
def step_fm(net, x, z, v, lam, c):
    y = x + lam[:, None]*z
    F = net(y, c)
    return (((F + lam[:, None]*z)/lam[:, None])**2).sum(1).mean()


def step_jvp(net, x, z, v, lam, c):
    y = x + lam[:, None]*z
    F, Fv = jvp(lambda u: net(u, c), (y,), (v,))
    fm = (((F + lam[:, None]*z)/lam[:, None])**2).sum(1)
    zeta = -(F.detach()/lam[:, None] + z)                       # (x - q)/lam with q detached
    pen = ((v*v).sum(1) + (v*Fv).sum(1) - (zeta*v).sum(1)**2)**2
    return (fm + pen).mean()


def step_jvp_vec(net, x, z, v, lam, c):
    y = x + lam[:, None]*z
    F, Fv = jvp(lambda u: net(u, c), (y,), (v,))
    fm = (((F + lam[:, None]*z)/lam[:, None])**2).sum(1)
    zeta = -(F.detach()/lam[:, None] + z)
    pen = ((v + Fv - (zeta*v).sum(1, keepdim=True)*zeta)**2).sum(1)
    return (fm + pen).mean()


def step_fd1(net, x, z, v, lam, c, eps=0.1):
    """one-sided finite difference with a random sign folded into v; step eps*lam."""
    y = x + lam[:, None]*z; h = eps*lam[:, None]
    F = net(y, c); Fp = net(y + h*v, c)
    fm = (((F + lam[:, None]*z)/lam[:, None])**2).sum(1)
    zeta = -(F.detach()/lam[:, None] + z)
    pen = ((v*v).sum(1) + (v*(Fp - F)/h).sum(1) - (zeta*v).sum(1)**2)**2
    return (fm + pen).mean()


def step_fd2(net, x, z, v, lam, c, eps=0.1):
    y = x + lam[:, None]*z; h = eps*lam[:, None]
    F = net(y, c); Fp = net(y + h*v, c); Fm = net(y - h*v, c)
    fm = (((F + lam[:, None]*z)/lam[:, None])**2).sum(1)
    zeta = -(F.detach()/lam[:, None] + z)
    pen = ((v*v).sum(1) + (v*(Fp - Fm)/(2*h)).sum(1) - (zeta*v).sum(1)**2)**2
    return (fm + pen).mean()


def step_dbl(net, x, z, v, lam, c):
    """reverse-over-reverse: J^T v by autograd.grad with create_graph, then v . (J^T v)."""
    y = (x + lam[:, None]*z).requires_grad_(True)
    F = net(y, c)
    JTv, = torch.autograd.grad((F*v).sum(), y, create_graph=True)
    fm = (((F + lam[:, None]*z)/lam[:, None])**2).sum(1)
    zeta = -(F.detach()/lam[:, None] + z)
    pen = ((v*v).sum(1) + (v*JTv).sum(1) - (zeta*v).sum(1)**2)**2
    return (fm + pen).mean()


def step_head(net, head, x, z, v, lam, c):
    y = x + lam[:, None]*z
    F = net(y, c)
    fm = (((F + lam[:, None]*z)/lam[:, None])**2).sum(1)
    tgt = ((F.detach()/lam[:, None] + z)**2).sum(1)             # |x - q|^2/lam^2
    r = head(torch.cat([y, c[:, None]/999], 1)).squeeze(1)
    return (fm + (r - tgt)**2).mean()


def timeit(fn, n=6, warm=2):
    for _ in range(warm): fn()
    t = time.perf_counter()
    for _ in range(n): fn()
    return (time.perf_counter() - t)/n


P('== (1) D = 30 MLP (PointResidualCore), batch 4096, eager, CPU 8 threads')
D, B = 30, 4096
net = PointResidualCore(D)
for p in net.parameters():                                        # the output layer is zero-initialised: randomise so all paths are live
    if p.abs().sum() == 0: nn.init.normal_(p, std=0.02)
P('  parameters:', sum(p.numel() for p in net.parameters()))
head = nn.Sequential(nn.Linear(D + 1, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 1))
opt = torch.optim.AdamW(list(net.parameters()) + list(head.parameters()), 1e-5)
data = batch(B, D)


def make(stepf, model=net, frac=1.0):
    def run():
        opt.zero_grad(set_to_none=True)
        if frac < 1.0:                                           # penalty on a sub-batch: FM on the rest
            k = int(B*frac)
            loss = stepf(model, *[t[:k] for t in data])*frac + step_fm(model, *[t[k:] for t in data])*(1 - frac)
        else:
            loss = stepf(model, *data)
        loss.backward(); opt.step()
        return float(loss)
    return run


variants = {'FM only': make(step_fm), 'FM + scalar per-probe, JVP': make(step_jvp), 'FM + vector per-probe, JVP': make(step_jvp_vec),
            'FM + per-probe, one-sided FD': make(step_fd1), 'FM + per-probe, central FD': make(step_fd2),
            'FM + per-probe, double backward': make(step_dbl), 'FM + per-probe JVP on 25% of the batch': make(step_jvp, frac=0.25),
            'FM + Response head': (lambda: (opt.zero_grad(), step_head(net, head, *data).backward(), opt.step()))}
t = {}
for k, f in variants.items():
    t[k] = timeit(f); P(f'  {k:42s} {1e3*t[k]:8.1f} ms   x{t[k]/t["FM only"]:.2f}')
out['mlp_eager_ms'] = {k: 1e3*v for k, v in t.items()}
out['mlp_eager_ratio'] = {k: v/t['FM only'] for k, v in t.items()}

# consistency of the estimators themselves (same probe): JVP vs double backward vs FD, float32
with torch.no_grad():
    x, z, v, lam, c = data; y = x + lam[:, None]*z
    _, Fv = jvp(lambda u: net(u, c), (y,), (v,)); a = (v*Fv).sum(1)
    h = 0.1*lam[:, None]
    fd2 = (v*(net(y + h*v, c) - net(y - h*v, c))/(2*h)).sum(1); fd1 = (v*(net(y + h*v, c) - net(y, c))/h).sum(1)
yy = y.clone().requires_grad_(True)
JTv, = torch.autograd.grad((net(yy, c)*v).sum(), yy); b = (v*JTv).sum(1)
P(f'  v.(dF/dy v), float32: |JVP - double-backward| max {float((a-b).abs().max()):.2e} (scale {float(a.abs().mean()):.2e})')
for lo, hi in [(1e-5, 1e-4), (1e-4, 1e-3), (1e-3, 1e-2), (1e-2, 1)]:
    m = (lam >= lo) & (lam < hi)
    P(f'    lam in [{lo:g}, {hi:g}): rms(FD central - JVP) {float((fd2-a)[m].square().mean().sqrt()):.3e}, rms(FD one-sided - JVP) '
      f'{float((fd1-a)[m].square().mean().sqrt()):.3e}, rms JVP value {float(a[m].square().mean().sqrt()):.3e}')
    out[f'fd_error_lam_{lo:g}_{hi:g}'] = dict(central=float((fd2-a)[m].square().mean().sqrt()), one_sided=float((fd1-a)[m].square().mean().sqrt()),
                                             jvp_rms=float(a[m].square().mean().sqrt()))

P('== (2) torch.compile of the same step functions (default inductor backend, CPU)')
for name, stepf in [('FM only', step_fm), ('scalar per-probe JVP', step_jvp), ('vector per-probe JVP', step_jvp_vec), ('central FD', step_fd2), ('double backward', step_dbl)]:
    try:
        cf = torch.compile(stepf, dynamic=False)
        t0 = time.time(); l0 = cf(net, *data); l0.backward(); tc = time.time() - t0
        ref = stepf(net, *data)

        def run():
            opt.zero_grad(set_to_none=True); l = cf(net, *data); l.backward(); opt.step()
        tt = timeit(run, n=5, warm=1)
        P(f'  {name:24s} compiled OK (first call {tc:.0f}s); loss compiled {float(l0):.6g} vs eager {float(ref):.6g}; step {1e3*tt:.1f} ms')
        out[f'compile/{name}'] = dict(ok=True, ms=1e3*tt, loss_compiled=float(l0), loss_eager=float(ref))
    except Exception as e:
        P(f'  {name:24s} FAILED under torch.compile: {type(e).__name__}: {str(e)[:300]}')
        out[f'compile/{name}'] = dict(ok=False, error=f'{type(e).__name__}: {str(e)[:300]}')

P('== (3) forward-mode JVP + backward through U-Net / DiT style ops (tiny image model, 3x32x32, batch 8)')


class Attn(nn.Module):
    def __init__(s, ch, heads=4):
        super().__init__(); s.n = nn.GroupNorm(8, ch); s.qkv = nn.Conv2d(ch, 3*ch, 1); s.o = nn.Conv2d(ch, ch, 1); s.h = heads

    def forward(s, x):
        B, C, H, W = x.shape
        q, k, v = s.qkv(s.n(x)).reshape(B, 3, s.h, C//s.h, H*W).transpose(-1, -2).unbind(1)
        return x + s.o(Fn.scaled_dot_product_attention(q, k, v).transpose(-1, -2).reshape(B, C, H, W))


class Res(nn.Module):
    def __init__(s, ci, co, cd):
        super().__init__(); s.n1 = nn.GroupNorm(8, ci); s.c1 = nn.Conv2d(ci, co, 3, padding=1); s.e = nn.Linear(cd, co)
        s.n2 = nn.GroupNorm(8, co); s.c2 = nn.Conv2d(co, co, 3, padding=1); s.sk = nn.Conv2d(ci, co, 1) if ci != co else nn.Identity()

    def forward(s, x, e):
        h = s.c1(Fn.silu(s.n1(x))) + s.e(e)[:, :, None, None]
        return s.sk(x) + s.c2(Fn.silu(s.n2(h)))


class TinyUNet(nn.Module):
    def __init__(s, ch=32, cd=64):
        super().__init__()
        s.emb = nn.Sequential(nn.Linear(1, cd), nn.SiLU(), nn.Linear(cd, cd)); s.i = nn.Conv2d(3, ch, 3, padding=1)
        s.d1 = Res(ch, ch, cd); s.down = nn.Conv2d(ch, 2*ch, 3, stride=2, padding=1); s.m = Res(2*ch, 2*ch, cd); s.a = Attn(2*ch)
        s.ln = nn.LayerNorm(2*ch); s.u1 = Res(3*ch, ch, cd); s.o = nn.Conv2d(ch, 3, 3, padding=1)

    def forward(s, x, c):
        e = s.emb(c[:, None]); h0 = s.d1(s.i(x), e)
        h = s.a(s.m(s.down(h0), e)); h = s.ln(h.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        h = Fn.interpolate(h, scale_factor=2, mode='nearest')
        return s.o(Fn.silu(s.u1(torch.cat([h, h0], 1), e)))


un = TinyUNet(); ou = torch.optim.AdamW(un.parameters(), 1e-4)
xi, zi, vi = torch.randn(8, 3, 32, 32), torch.randn(8, 3, 32, 32), torch.randn(8, 3, 32, 32); li = torch.rand(8)*0.5 + 0.01; ci = li.log()


def im_fm():
    ou.zero_grad(set_to_none=True); y = xi + li[:, None, None, None]*zi; F = un(y, ci)
    (((F + li[:, None, None, None]*zi)/li[:, None, None, None])**2).flatten(1).sum(1).mean().backward(); ou.step()


def im_loss_jvp(model):
    l4 = li[:, None, None, None]; y = xi + l4*zi
    F, Fv = jvp(lambda u: model(u, ci), (y,), (vi,))
    fm = (((F + l4*zi)/l4)**2).flatten(1).sum(1); zeta = -(F.detach()/l4 + zi)
    pen = ((vi*vi).flatten(1).sum(1) + (vi*Fv).flatten(1).sum(1) - (zeta*vi).flatten(1).sum(1)**2)**2
    return (fm + 1e-6*pen).mean()


def im_jvp():
    ou.zero_grad(set_to_none=True); im_loss_jvp(un).backward(); ou.step()


def im_fd():
    ou.zero_grad(set_to_none=True); l4 = li[:, None, None, None]; y = xi + l4*zi; h = 0.1*l4
    F = un(y, ci); Fp = un(y + h*vi, ci)
    fm = (((F + l4*zi)/l4)**2).flatten(1).sum(1); zeta = -(F.detach()/l4 + zi)
    pen = ((vi*vi).flatten(1).sum(1) + (vi*(Fp - F)/h).flatten(1).sum(1) - (zeta*vi).flatten(1).sum(1)**2)**2
    (fm + 1e-6*pen).mean().backward(); ou.step()


def im_dbl():
    ou.zero_grad(set_to_none=True); l4 = li[:, None, None, None]; y = (xi + l4*zi).requires_grad_(True)
    F = un(y, ci); JTv, = torch.autograd.grad((F*vi).sum(), y, create_graph=True)
    fm = (((F + l4*zi)/l4)**2).flatten(1).sum(1); zeta = -(F.detach()/l4 + zi)
    pen = ((vi*vi).flatten(1).sum(1) + (vi*JTv).flatten(1).sum(1) - (zeta*vi).flatten(1).sum(1)**2)**2
    (fm + 1e-6*pen).mean().backward(); ou.step()


ti = {}
for k, f in [('FM only', im_fm), ('FM + per-probe JVP', im_jvp), ('FM + per-probe one-sided FD', im_fd), ('FM + per-probe double backward', im_dbl)]:
    try:
        ti[k] = timeit(f, n=5, warm=1); P(f'  {k:34s} OK   {1e3*ti[k]:8.1f} ms   x{ti[k]/ti["FM only"]:.2f}')
    except Exception as e:
        P(f'  {k:34s} FAILED: {type(e).__name__}: {str(e)[:300]}')
        out[f'image_fail/{k}'] = str(e)[:300]
out['image_eager_ratio'] = {k: v/ti['FM only'] for k, v in ti.items()}
# gradient of the JVP penalty w.r.t. parameters agrees with the double-backward one
g1 = torch.autograd.grad(im_loss_jvp(un), list(un.parameters()), allow_unused=True)
l4 = li[:, None, None, None]; y = (xi + l4*zi).requires_grad_(True); F = un(y, ci); JTv, = torch.autograd.grad((F*vi).sum(), y, create_graph=True)
fm = (((F + l4*zi)/l4)**2).flatten(1).sum(1); zeta = -(F.detach()/l4 + zi)
pen = ((vi*vi).flatten(1).sum(1) + (vi*JTv).flatten(1).sum(1) - (zeta*vi).flatten(1).sum(1)**2)**2
g2 = torch.autograd.grad((fm + 1e-6*pen).mean(), list(un.parameters()), allow_unused=True)
num = sum(float(((a - b)**2).sum()) for a, b in zip(g1, g2) if a is not None); den = sum(float((b**2).sum()) for b in g2 if b is not None)
P(f'  parameter gradient, JVP-penalty vs double-backward-penalty: relative L2 difference {math.sqrt(num/den):.2e}')
out['image_grad_rel_diff'] = math.sqrt(num/den)
try:
    cu = torch.compile(im_loss_jvp); t0 = time.time(); l = cu(un); l.backward()
    P(f'  torch.compile(JVP penalty on the tiny U-Net): OK (first call {time.time()-t0:.0f}s), loss {float(l):.6g} vs eager {float(im_loss_jvp(un)):.6g}')
    out['image_compile_jvp'] = True
except Exception as e:
    P(f'  torch.compile(JVP penalty on the tiny U-Net) FAILED: {type(e).__name__}: {str(e)[:300]}'); out['image_compile_jvp'] = str(e)[:300]
json.dump(out, open(HERE/'check3_torchfunc_cost.json', 'w'), indent=1)
