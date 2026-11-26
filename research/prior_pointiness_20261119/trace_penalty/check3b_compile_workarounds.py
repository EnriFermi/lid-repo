"""Check 3b: torch.compile and forward-mode AD on the repo MLP (CPU): whole-function compile with torch.func.jvp,
jvp around a compiled network, torch.autograd.forward_ad inside compile, and a hand-written tangent pass."""
import torch, torch.nn as nn, torch.nn.functional as Fn, sys, time, math, warnings
warnings.filterwarnings('ignore')
from torch.func import jvp
import torch.autograd.forward_ad as fwAD
sys.path.insert(0,'/home/coder/project/lid-repo')
from models.point_residual_field import PointResidualCore
torch.set_num_threads(8)
net = PointResidualCore(30)
for p in net.parameters():
    if p.abs().sum()==0: nn.init.normal_(p,std=0.02)
y=torch.randn(4096,30); v=torch.randn(4096,30); c=torch.rand(4096)*999
def pen(model):
    F,Fv = jvp(lambda u: model(u,c),(y,),(v,))
    return ((v*Fv).sum(1)**2).mean()+ (F**2).mean()
ref=pen(net); print('eager', float(ref))
# (0) full error
try:
    l=torch.compile(pen)(net); l.backward(); print('compile whole: ok', float(l))
except Exception as e:
    s=str(e); print('compile whole FAILED:', s[:200].replace('\n',' '), '...', s[-700:].replace('\n',' | '))
# (a) jvp around compiled core
try:
    cn=torch.compile(net); l=pen(cn); l.backward(); print('(a) jvp around compiled net: ok', float(l))
    t=time.perf_counter()
    for _ in range(5): l=pen(cn); l.backward()
    print('   time', (time.perf_counter()-t)/5)
except Exception as e:
    print('(a) FAILED', str(e)[:300].replace('\n',' '))
t=time.perf_counter()
for _ in range(5): l=pen(net); l.backward()
print('   eager time', (time.perf_counter()-t)/5)
# (b) forward_ad dual tensors inside compile
def pen_fw(model):
    with fwAD.dual_level():
        out = model(fwAD.make_dual(y,v), c); F,Fv = fwAD.unpack_dual(out)
        return ((v*Fv).sum(1)**2).mean()+(F**2).mean()
try:
    print('(b0) fwAD eager', float(pen_fw(net)))
    l=torch.compile(pen_fw)(net); l.backward(); print('(b) fwAD inside compile: ok', float(l))
except Exception as e:
    print('(b) FAILED', str(e)[:300].replace('\n',' '))
# (c) hand-written tangent propagation for this MLP (plain ops; compiles like any forward)
def silu_t(h, dh):
    s=torch.sigmoid(h); return h*s, dh*(s*(1+h*(1-s)))
def ln_t(mod, h, dh):
    mu=h.mean(-1,keepdim=True); hc=h-mu; var=hc.square().mean(-1,keepdim=True); r=torch.rsqrt(var+mod.eps); n=hc*r
    dc=dh-dh.mean(-1,keepdim=True); dn=(dc-n*(n*dc).mean(-1,keepdim=True))*r
    return n*mod.weight+mod.bias, dn*mod.weight
def tangent_forward(m, x, dx, cond):
    time_=cond[:,None]*m.condition_frequencies
    e=m.condition(torch.cat((time_.sin(),time_.cos()),1))
    h=m.input(x); dh=dx@m.input.weight.T
    for b in m.blocks:
        gain,bias=b.modulation(e).chunk(2,1)
        n,dn=ln_t(b.norm,h,dh); a=n*(1+.1*gain)+.1*bias; da=dn*(1+.1*gain)
        a,da=silu_t(a,da); a,da=b.first(a),da@b.first.weight.T
        a,da=silu_t(a,da); a,da=b.second(a),da@b.second.weight.T
        h,dh=h+a,dh+da
    h,dh=silu_t(h,dh)
    return m.output(h), dh@m.output.weight.T
def pen_hand(model):
    F,Fv=tangent_forward(model,y,v,c); return ((v*Fv).sum(1)**2).mean()+(F**2).mean()
print('(c0) hand tangent eager', float(pen_hand(net)))
ch=torch.compile(pen_hand); l=ch(net); l.backward(); print('(c) hand tangent compiled: ok', float(l))
for f,name in ((pen_hand,'hand eager'),(ch,'hand compiled')):
    t=time.perf_counter()
    for _ in range(5): l=f(net); l.backward()
    print('   time',name,(time.perf_counter()-t)/5)
def fm(model): return (model(y,c)**2).mean()
cf=torch.compile(fm); l=cf(net); l.backward()
for f,name in ((fm,'plain fwd+bwd eager'),(cf,'plain compiled')):
    t=time.perf_counter()
    for _ in range(5): l=f(net); l.backward()
    print('   time',name,(time.perf_counter()-t)/5)
