"""Smoke check for grid_v2: the Gaussian cell (beta = 2, nu = inf) with the corrected part ('pixel_gent', grid_v2 arch)
must equal the old grid model ('pixel', common.TwoHead).
  1. same initial state dict (seed 0, after fit_prior);
  2. eager fp32 forward of both heads on 512 noisy fit images at random t: max |diff|;
  3. readout (Full, Response) at lam in {0.1, 1} on 64 holdout images: max |diff|;
  4. 300 training steps of the grid recipe (CUDA graph, bf16, compile) from seed 0: loss trajectories and final EMA weights.
Writes smoke_gauss_check.json.
"""
import json
from types import SimpleNamespace

import numpy as np
import torch

import common as C
import model_gp as MG
import train as TR

OLD_BUILD = C.build


def main():
    data = C.datasets('cuda')
    recipe = json.loads((C.HERE/'recipe_grid_v2.json').read_text())
    old_arch = json.loads(recipe['train']['arch']); old_arch['precond'] = 'pixel'
    new_arch = {**old_arch, 'precond': 'pixel_gent', 'src': ['2', 'inf']}
    out = {}
    m_old = OLD_BUILD(old_arch, 0).cuda(); m_old.fit_prior(data['fit'])
    m_new = MG.build(new_arch, 0).cuda(); m_new.fit_prior(data['fit'])
    so, sn = m_old.state_dict(), m_new.state_dict()
    out['same_keys'] = sorted(so) == sorted(sn)
    out['init_max_abs_diff'] = max(float((so[k].double()-sn[k].double()).abs().max()) for k in so)
    g = torch.Generator(device='cuda'); g.manual_seed(3)
    x = data['fit'][:512]; t = torch.rand(512, device='cuda', generator=g)*0.998+0.001
    z = torch.randn(x.shape, device='cuda', generator=g); tt = t[:, None, None, None]; y = tt*x+(1-tt)*z
    with torch.no_grad():
        vo, s_o = m_old(y, t); vn, s_n = m_new(y, t)
    out['forward_max_abs_diff'] = dict(v=float((vo-vn).abs().max()), s=float((s_o-s_n).abs().max()))
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    rd = {}
    for lam in (0.1, 1.0):
        Fo, Ro = C.readout(m_old.eval(), data['holdout'][:64], lam, 16)
        Fn, Rn = C.readout(m_new.eval(), data['holdout'][:64], lam, 16)
        rd[str(lam)] = dict(full=float(np.abs(Fo-Fn).max()), response=float(np.abs(Ro-Rn).max()))
    out['readout_max_abs_diff'] = rd
    tr = {}
    for tag, arch, build in (('old', old_arch, OLD_BUILD), ('new', new_arch, MG.build)):
        C.build = build
        a = SimpleNamespace(**{**TR.DEFAULTS, **recipe['train'], 'arch': json.dumps(arch), 'name': tag,
                               'out': str(C.HERE/'logs/smoke_gauss'), 'seed': 0, 'beta': '2', 'nu': 'inf',
                               'graph': True, 'log_every': 100, 'steps': 300, 'eval': False, 'probes': 16})
        model, info, _ = TR.train(a, data=data, log=lambda *x: None)
        tr[tag] = dict(losses=np.load(C.HERE/f'logs/smoke_gauss/{tag}/losses.npy'),
                       sd={k: v.detach().float().clone() for k, v in model.state_dict().items()},
                       steps_per_s=info['steps_per_s'], compile_seconds=info['compile_seconds'])
        del model; torch.cuda.empty_cache()
    C.build = MG.build
    lo, ln = tr['old']['losses'], tr['new']['losses']
    out['train300'] = dict(
        loss_max_abs_diff=float(np.abs(lo-ln).max()), loss_max_rel_diff=float((np.abs(lo-ln)/np.abs(lo)).max()),
        loss_mean_last100=dict(old=lo[-100:].mean(0).tolist(), new=ln[-100:].mean(0).tolist()),
        ema_weight_max_abs_diff=max(float((tr['old']['sd'][k].double()-tr['new']['sd'][k].double()).abs().max())
                                    for k in tr['old']['sd']),
        steps_per_s=dict(old=tr['old']['steps_per_s'], new=tr['new']['steps_per_s']),
        compile_seconds=dict(old=tr['old']['compile_seconds'], new=tr['new']['compile_seconds']))
    print(json.dumps(out, indent=1))
    (C.HERE/'smoke_gauss_check.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
