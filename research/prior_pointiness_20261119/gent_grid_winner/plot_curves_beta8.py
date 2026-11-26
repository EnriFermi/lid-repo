"""LID curves (Response = trace of the denoiser Jacobian) of the beta = 8 sources, one line per nu: exact vs trained.

Random variables: x = one of the 256 trace points (test rows 0..255, protocol test order; every point has the task's true
LID d), each point weight 1/256; lambda = one of the 29 protocol scales (normalised units).
  exact  T*(x, lambda)  = trace_exact/<task>.npz T[source b8_n<nu>, x, k]   (exact trace for that noise law)
  model  T_m(x, lambda) = runs/b8_n<nu>/seed<s>/<task>/test_scale_curves.npz common_response[x, k]
Curves = mean over the 256 points.  Exact: lambda where any point has no Monte Carlo estimate (uniform, one lambda per
source) is left as a gap.  Model: mean over 3 seeds, band = seed min..max.  Markers: each seed's selected lambda*
(rule full, results_table.json selected_index), placed at that seed's own mean Response.
Rescaled figure: x = lambda * s_d, s_d^2 = (nu - 2) / (nu + D - d - 2), D = 30 (s = 1 for nu = inf); s_d^2 is the
coordinate variance of the kernel restricted to the data's d-dim subspace, and T* - d ~ lambda^2 s_d^2 Delta log p.
Model error: e(lambda) = mean over the points with a finite T* of |T_m - T*| (= trace_quality_table mae_per_lam),
mean over seeds, band = seed min..max.
Gates: (A) mean_x |T_m - d| at the selected index == at_selected_table.json trace_m256 (all beta = 8 models, rule full);
(B) e(lambda) == trace_quality_table.json mae_per_lam; (C) exact Gaussian curve vs independent references where those
are known to be correct (discussion.md 2026-11-21 trace_exact entry): seed_pilot Tref for exp / gaussian4 / sphere4 (all
lambda), spiral (lambda <= 7.5), spaghetti (lambda <= 0.21), uniform (closed form, all lambda; T* there is Monte Carlo);
crescent vs the semi-analytic crescent_gauss_ref.npz (the pilot Tref under-resolves the crescent tips).

  python -B plot_curves_beta8.py  -> curves_beta8_by_nu.png, curves_beta8_by_nu_rescaled.png, model_error_beta8_by_nu.png,
                                     curves_beta8_by_nu.json (gates + summary numbers)
"""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from at_selected_common import HERE, TASKS, TASK_DIR, D_TASK, NUS, selection_rows

D = 30
SEEDS = (0, 1, 2)
NU_LABEL = {n: ('ν=∞' if n == 'inf' else f'ν={n}') for n in NUS}
# viridis by nu: nu = inf darkest, nu = 2.5 lightest (top of the map cut at 0.85 so the line stays visible on white)
COL = {n: plt.cm.viridis(v) for n, v in zip(NUS, np.linspace(0.85, 0.0, len(NUS)))}
N_LAM1 = 13
YMIN_ERR = 2e-3


def _logk(r, nu):
    # beta = 8 generalized-t profile (scale-free): log k(r)
    return -r**8/8 if nu == 'inf' else -(float(nu)+D)/8*np.log1p(r**8/float(nu))

def _M(j, nu):
    # radial moment M(j) = int_0^inf r^j k(r) dr, on a log grid
    u = np.linspace(-12, 60.0 if nu != "inf" else np.log(4.0), 400001); r = np.exp(u)
    lw = (j+1)*u + _logk(r, nu); m = lw.max()
    return np.exp(m)*np.trapezoid(np.exp(lw-m), u)

def s_d(nu, d):
    # coordinate variance of the kernel restricted to a d-dim subspace, unit coordinate variance: s_d^2 = h(d)/h(D),
    # h(j) = M(j+1)/(j M(j-1)) (BOARD 4k.1, generalized t with beta = 8)
    h = lambda j: _M(j+1, nu)/(j*_M(j-1, nu))
    return float(np.sqrt(h(d)/h(D)))


def load():
    sel = {r['rel']: r for rule, r in selection_rows() if rule == 'full' and r['beta'] == '8'}
    data = {}
    for task, _ in TASKS:
        z = np.load(HERE/'trace_exact'/f'{task}.npz')
        srcs = [str(s) for s in z['sources']]
        lam = z['lam']
        g = dict(lam=lam, d=D_TASK[task], tref=z['Tref_gauss'], nu={})
        for nu in NUS:
            T = z['T'][srcs.index(f'b8_n{nu}')]
            R, kstar = [], []
            for s in SEEDS:
                rel = f'b8_n{nu}/seed{s}/{TASK_DIR[task]}'
                run = HERE/'runs'/rel
                assert (run/'complete.json').exists(), rel
                c = np.load(run/'test_scale_curves.npz')
                assert np.allclose(c['common_scales'], lam, rtol=1e-12), rel
                R.append(c['common_response'][:256].astype(np.float64))
                r = sel[rel]
                k = int(r['selected_index'])
                assert abs(lam[k]-r['selected_lambda']) <= 1e-12*lam[k]
                kstar.append(k)
            g['nu'][nu] = dict(T=T, R=np.array(R), kstar=kstar)
        if task == 'crescent':
            g['semi'] = np.load(HERE/'trace_exact'/'crescent_gauss_ref.npz')['T']
        if task == 'uniform':
            g['gauss_err'] = z['err'][srcs.index('b2_ninf')]
        data[task] = g
    return data


def curves(g, nu):
    e = g['nu'][nu]
    T, R = e['T'], e['R']
    exact = T.mean(0)                                      # NaN (gap) where any point has no estimate
    per_seed = R.mean(1)                                   # (3, 29) mean over points
    valid = np.isfinite(T)
    err = np.array([np.nanmean(np.where(valid, np.abs(Rs-T), np.nan), 0) for Rs in R])   # (3, 29)
    return exact, per_seed, err


def gates(data):
    tab = {(r['rel']): r for r in json.loads((HERE/'at_selected_table.json').read_text())['models']
           if r['rule'] == 'full' and r['beta'] == '8'}
    tq = {r['rel']: r for r in json.loads((HERE/'trace_exact'/'trace_quality_table.json').read_text())['models']}
    gA, gB, rowsA = [], [], []
    for task, _ in TASKS:
        g = data[task]
        for nu in NUS:
            e = g['nu'][nu]
            _, _, err = curves(g, nu)
            for i, s in enumerate(SEEDS):
                rel = f'b8_n{nu}/seed{s}/{TASK_DIR[task]}'
                k = e['kstar'][i]
                v = np.isfinite(e['T'][:, k])
                m = float(np.abs(e['R'][i][v, k]-g['d']).mean())
                gA.append(abs(m-tab[rel]['trace_m256']))
                rowsA.append(dict(rel=rel, k=k, mine=m, table=tab[rel]['trace_m256']))
                gB.append(float(np.abs(err[i]-np.array(tq[rel]['mae_per_lam'])).max()))
    known = dict(exp=None, gaussian4=None, sphere4=None, spiral=7.6, spaghetti=0.22, uniform=None, crescent=None)
    gC = {}
    for task, _ in TASKS:
        g = data[task]
        lam = g['lam']
        Tg = g['nu']['inf']['T']
        ref, name = (g['semi'], 'crescent_gauss_ref (semi-analytic)') if task == 'crescent' else (g['tref'], 'seed_pilot Tref')
        msk = np.ones(len(lam), bool) if known[task] is None else lam <= known[task]
        v = np.isfinite(Tg) & msk[None, :]
        dif = np.where(v, Tg-ref, np.nan)
        cur = np.nanmean(dif, 0)[msk]
        row = dict(reference=name, lam_max=float(lam[msk].max()), n_lam=int(msk.sum()),
                   max_abs_diff_points=float(np.nanmax(np.abs(dif))), max_abs_diff_mean_curve=float(np.nanmax(np.abs(cur))))
        if task == 'uniform':
            # Monte Carlo T*: the draws are shared over points and lambda (mc.py), so point errors are correlated and an SE of
            # the mean curve from independent point SEs would be too small; report the relative mean-curve difference and
            # the per-point z (cells with SE > 0) instead
            se = np.where(v, g['gauss_err'], np.nan)
            z = np.where(se > 0, dif/se, np.nan)
            row['max_rel_diff_mean_curve'] = float(np.nanmax(np.abs(np.nanmean(dif, 0)/np.nanmean(np.where(v, ref, np.nan), 0))))
            row['rms_point_z'] = float(np.sqrt(np.nanmean(z**2)))
            row['frac_point_abs_z_gt_3'] = float(np.nanmean(np.abs(z) > 3))
        gC[task] = row
    i = int(np.argmax(gA))
    return dict(A_m256_vs_at_selected_table=dict(n_models=len(gA), max_abs_diff=float(max(gA)), worst=rowsA[i],
                                                 examples=rowsA[:: max(1, len(rowsA)//5)][:5]),
                B_error_curve_vs_trace_quality_table=dict(n_models=len(gB), max_abs_diff=float(max(gB))),
                C_exact_gaussian_vs_reference=gC)


def panel_grid(title):
    fig, axes = plt.subplots(2, 4, figsize=(21, 9.6), layout='constrained')
    fig.suptitle(title, fontsize=12)
    return fig, axes


def style_ax(ax, name, xlabel):
    ax.set_xscale('log')
    ax.set_title(name, fontsize=12)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.grid(True, which='major', color='0.88', lw=0.6)
    ax.tick_params(labelsize=9)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)


def draw_curves(data, rescale, out):
    xl = 'λ · s_d   (s_d² = coordinate variance of the kernel slice, D = 30)' if rescale else 'λ (protocol, normalised units)'
    title = ('LID curves of the β = 8 sources: mean over the first 256 test points of the Response (trace of the denoiser '
             'Jacobian) vs ' + ('λ·s_d' if rescale else 'λ') +
             '.\nSolid = exact T*(x, λ) for the model\'s own noise law; dashed = trained models, mean over 3 seeds, band = seed '
             'min–max; markers = each seed\'s selected λ* (rule Full) at that seed\'s own curve.\n'
             'Response only: there is no exact Full for non-Gaussian kernels.' +
             ('  Theory: T* − d ≈ λ² s_d² Δlog p, so the exact curves should collapse at small λ·s_d.' if rescale else ''))
    fig, axes = panel_grid(title)
    clip_notes = {}
    for ax, (task, name) in zip(axes.flat, TASKS):
        g = data[task]; lam = g['lam']; d = g['d']
        ref = max(d, max(np.nanmax(curves(g, nu)[0]) for nu in NUS))
        top_all = max(curves(g, nu)[1].max() for nu in NUS)
        bot_all = min(min(curves(g, nu)[1].min() for nu in NUS), 0.0)
        top = top_all+0.04*ref if top_all <= 2*ref else 1.6*ref
        span = top-bot_all
        ax.set_ylim(bot_all-0.04*span, top)
        ax.axhline(d, color='0.35', lw=1.2, ls=':', zorder=1)
        off = []
        for nu in NUS:
            exact, ps, _ = curves(g, nu)
            x = lam*(s_d(nu, d) if rescale else 1.0)
            c = COL[nu]
            ax.plot(x, exact, color=c, lw=2.0, zorder=3)
            ax.fill_between(x, ps.min(0), ps.max(0), color=c, alpha=0.13, lw=0, zorder=2)
            ax.plot(x, ps.mean(0), color=c, lw=1.6, ls=(0, (4, 2.2)), zorder=4)
            for i, k in enumerate(g['nu'][nu]['kstar']):
                ax.plot(x[k], ps[i, k], 'o', ms=7, mfc=c, mec='white', mew=1.0, zorder=6)
            if ps.mean(0).max() > top:
                kk = np.where(ps.mean(0) > top)[0]
                off.append((nu, [(float(lam[k]), float(ps.mean(0)[k])) for k in kk]))
        if off:
            by_lam = {}
            for nu, pts in off:
                for l, v in pts:
                    by_lam.setdefault(l, []).append(f'{NU_LABEL[nu][2:]}: {v:.1f}')
            txt = ('model mean above the axis (ν: value)\n' +
                   '\n'.join(f'λ = {l:.2g}:  ' + ', '.join(s) for l, s in sorted(by_lam.items())))
            ax.text(0.98, 0.97, txt, transform=ax.transAxes, va='top', ha='right', fontsize=8,
                    color='0.25', zorder=10, bbox=dict(fc='white', ec='0.8', lw=0.6, alpha=0.95))
            clip_notes[task] = off
        style_ax(ax, name, xl)
        ax.set_ylabel('mean Response (LID estimate)', fontsize=10)
    legend_ax(axes.flat[-1], kind='curves')
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(out, flush=True)
    return clip_notes


def legend_ax(ax, kind):
    ax.axis('off')
    h = [Line2D([], [], color=COL[n], lw=2.6, label=NU_LABEL[n]) for n in NUS]
    l1 = ax.legend(handles=h, title='noise: β = 8, generalized t, ν', loc='upper left', fontsize=11, title_fontsize=11,
                   frameon=False, bbox_to_anchor=(0.0, 1.0))
    ax.add_artist(l1)
    if kind == 'curves':
        h2 = [Line2D([], [], color='0.2', lw=2.0, label='exact T* (own noise law)'),
              Line2D([], [], color='0.2', lw=1.6, ls=(0, (4, 2.2)), label='trained, mean of 3 seeds'),
              Patch(color='0.2', alpha=0.18, lw=0, label='seed min–max'),
              Line2D([], [], color='0.2', marker='o', ls='', ms=7, mec='white', label='selected λ* (Full), per seed'),
              Line2D([], [], color='0.35', lw=1.2, ls=':', label='true d')]
    else:
        h2 = [Line2D([], [], color='0.2', lw=1.8, label='mean of 3 seeds'),
              Patch(color='0.2', alpha=0.18, lw=0, label='seed min–max'),
              Line2D([], [], color='0.2', marker='o', ls='', ms=6, mec='white', label='at selected λ* (Full), per seed')]
    ax.legend(handles=h2, loc='upper left', fontsize=11, frameon=False, bbox_to_anchor=(0.0, 0.50))


def draw_error(data, out):
    fig, axes = plt.subplots(4, 4, figsize=(21, 17.5), layout='constrained')
    fig.suptitle('Trained-model error of the Response vs the exact trace, β = 8 sources: e(λ) = mean over the 256 test points '
                 'of |T_model(x, λ) − T*(x, λ)|, one line per ν (mean over 3 seeds, band = seed min–max).\n'
                 'Rows 1–2: vs λ.  Rows 3–4: vs λ·s_d, s_d² = coordinate variance of the kernel slice (> 1 for β = 8), D = 30.  If the model\'s error at a fixed λ '
                 'did not depend on ν, the lines in rows 1–2 would coincide.\n'
                 f'Response only (no exact Full for non-Gaussian kernels).  uniform: mean over the points with a Monte Carlo '
                 f'estimate.  y axis cut at {YMIN_ERR:g} (only λ ≳ 30 goes lower).', fontsize=12)
    for half, rescale in ((0, False), (1, True)):
        sub = axes[2*half:2*half+2]
        for ax, (task, name) in zip(sub.flat, TASKS):
            g = data[task]; lam = g['lam']; d = g['d']
            for nu in NUS:
                _, _, err = curves(g, nu)
                x = lam*(s_d(nu, d) if rescale else 1.0)
                c = COL[nu]
                ax.fill_between(x, err.min(0), err.max(0), color=c, alpha=0.13, lw=0)
                ax.plot(x, err.mean(0), color=c, lw=1.8)
                for i, k in enumerate(g['nu'][nu]['kstar']):
                    ax.plot(x[k], err[i, k], 'o', ms=6, mfc=c, mec='white', mew=0.9, zorder=6)
            ax.set_yscale('log')
            ax.set_ylim(bottom=YMIN_ERR)
            style_ax(ax, name, 'λ · s_d' if rescale else 'λ')
            ax.set_ylabel('mean |T_model − T*|', fontsize=10)
        legend_ax(sub.flat[-1], kind='error')
        sub.flat[-1].text(0.0, 0.18, ('rows 3–4: x = λ · s_d' if rescale else 'rows 1–2: x = λ'), fontsize=13,
                          transform=sub.flat[-1].transAxes, weight='bold')
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(out, flush=True)


def spread(g, which, rescale, window=(0.0039, 0.81)):
    """mean over a log-x grid in `window` of the spread over nu: which='exact' -> sd over nu of the exact mean curve (LID
    units); which='err' -> sd over nu of log10 e(lambda)."""
    xs = np.geomspace(window[0], window[1], 60)
    vals = []
    for nu in NUS:
        exact, _, err = curves(g, nu)
        x = g['lam']*(s_d(nu, g['d']) if rescale else 1.0)
        y = exact if which == 'exact' else np.log10(err.mean(0))
        ok = np.isfinite(y)
        lo, hi = x[ok].min(), x[ok].max()
        v = np.interp(np.log(xs), np.log(x[ok]), y[ok])
        v[(xs < lo*(1-1e-9)) | (xs > hi*(1+1e-9))] = np.nan
        vals.append(v)
    V = np.array(vals)
    keep = np.isfinite(V).all(0)
    return float(V[:, keep].std(0).mean()), int(keep.sum())


def summary(data):
    tab = [r for r in json.loads((HERE/'at_selected_table.json').read_text())['models'] if r['rule'] == 'full' and r['beta'] == '8']
    out = {}
    for task, _ in TASKS:
        g = data[task]; lam = g['lam']
        row = dict(d=g['d'])
        for nu in NUS:
            _, ps, err = curves(g, nu)
            rr = [r for r in tab if r['task'] == task and r['nu'] == nu]
            row[nu] = dict(s_d=s_d(nu, g['d']), lam_star=[float(lam[k]) for k in g['nu'][nu]['kstar']],
                           exact_minus_d_at_lamstar=float(np.mean([r['trace_b_signed'] for r in rr])),
                           model_minus_exact_at_lamstar=float(np.mean([r['trace_e_T_signed'] for r in rr])),
                           m256=float(np.mean([r['trace_m256'] for r in rr])),
                           err_per_lam=err.mean(0).tolist(), err_seed_min=err.min(0).tolist(), err_seed_max=err.max(0).tolist())
        ratio = {nu: (np.array(row[nu]['err_per_lam'][:N_LAM1])/np.array(row['inf']['err_per_lam'][:N_LAM1])).tolist() for nu in NUS}
        row['err_ratio_to_inf_lam_le_0p81'] = ratio
        row['spread_exact_lam'], _ = spread(g, 'exact', False)
        row['spread_exact_lam_sd'], _ = spread(g, 'exact', True)
        row['spread_log10err_lam'], _ = spread(g, 'err', False)
        row['spread_log10err_lam_sd'], _ = spread(g, 'err', True)
        out[task] = row
    return out


def main():
    data = load()
    gt = gates(data)
    print(json.dumps({k: (v if k == 'C_exact_gaussian_vs_reference' else {kk: vv for kk, vv in v.items() if kk != 'examples'})
                      for k, v in gt.items()}, indent=1, default=float))
    clip = draw_curves(data, False, HERE/'curves_beta8_by_nu.png')
    draw_curves(data, True, HERE/'curves_beta8_by_nu_rescaled.png')
    draw_error(data, HERE/'model_error_beta8_by_nu.png')
    sm = summary(data)
    lam = data['spiral']['lam']
    (HERE/'curves_beta8_by_nu.json').write_text(json.dumps(dict(description=__doc__, lam=lam.tolist(), gates=gt,
                                                                clipped_model_points=clip, summary=sm), indent=1, default=float))
    print(HERE/'curves_beta8_by_nu.json')


if __name__ == '__main__':
    main()
