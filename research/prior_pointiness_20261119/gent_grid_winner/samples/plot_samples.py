"""What the trained rectified-flow models generate (2026-11-21).

Models (seed 0, EMA weights at the last step, no checkpoint selection):
  * grid  : gent_grid_winner/runs/b2_ninf/seed0/<task>/model.pt (Gaussian source, 70 000 steps, batch 4096), 7 tasks;
  * v2a   : gauss_rf_autoresearch_20261121/runs/f1_b1024_u_1x/b1024_u_1x__<task>__s0/model.pt (same architecture and
            loss, batch 1024, 189 000 steps); loaded as eval_test.load_model does: the grid seed-0 TrainingResult is
            the template (its protocol normalisation is the one v2a was trained with, asserted in train_rf.py);
  * sources: gent_grid_winner/runs/<b?_n?>/seed0/<task>/model.pt for spiral and gaussian4 with
            (beta, nu) in {(2, 2.5), (2, 3), (2, 5), (2, inf), (8, 5), (8, inf), (inf, inf) = ball}.

Sampling: path Y_t = t X + (1 - t) Z; Z is drawn from the model's own source kernel (safe_noise.safe_gent_noise with
the model's beta, nu; for the ball it calls models.native_gent.gent_noise, R = U**(1/D)) on a fixed CUDA generator, the
same base Gaussian draw (hence the same directions) for every model of a task. Start Y_{0.001} = 0.999 Z, integrate
dY/dt = v(Y, 999 t) to t = 1 with Heun on a grid log-spaced in lambda = (1 - t)/t from 999 to 1e-4 (STEPS intervals,
the last one ends at lambda = 0, t = 1); FP32, TF32 off. Back to raw coordinates: x = y * scale + mean (protocol
normalisation of the checkpoint). Step check: the same draws with 2 * STEPS steps; the per-sample endpoint shift and
the change of every number below are stored.

Numbers per model (raw units, 5000 samples):
  rms_off  = sqrt(mean over samples and off-manifold coordinates of x_j^2); off-manifold = coordinates that are exactly
             0 in the whole train split (true data: 0);
  beyond   = share of samples with ||x - mean_train|| > max over the train split (100 000 points) of the same radius;
  shares   = gaussian4 / sphere4: share of samples per component, assigned by the signs of coords 0, 1
             (component k of the generator: 0 = (+3, +3), 1 = (-3, -3), 2 = (+3, -3), 3 = (-3, +3), scale 3**-k);
  gaussian4 also: per component, rms per active coordinate (coords 0-4) around its centre (truth 1, 1/3, 1/9, 1/27),
             the robust version 1.4826 * median |x_j - c_j| and the count of samples farther than 6 sigma_k in a coord;
  sphere4 also: median |dist to own centre (6 active coords) / radius - 1|, overall and per component;
  spiral also: t = 1/r and the wrapped angle residual atan2(x0, x1) - 1/r**2 (exactly 0 on the true spiral
             x0 = r sin(1/r**2), x1 = r cos(1/r**2)); median |residual| and share of samples per t-bin
             (|residual| ~ pi/2 = phase not reproduced);
  spaghetti also: Euclidean distance (30 coords) to the true curve (sin 2θ, ..., sin 21θ, 0, ...), grid + local
             refinement over θ (search accuracy ~2e-5, the median on the test points);
  max_radius_over_rmax = largest sample radius / Rmax.
Reference row 'data' = the same numbers for the 1000 test points.

  cd .../gent_grid_winner/samples && CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1 \
      /home/coder/project/lid-repo/.venv/bin/python -B plot_samples.py [--resample]
Outputs (this folder): samples.npz (all samples, STEPS), stats.json, samples_gauss_vs_v2a.png,
samples_sources_spiral_gaussian4.png.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpecFromSubplotSpec

MAIN = Path('/home/coder/project/lid-repo')
CODE = MAIN/'worktrees/lid-gent-flow-20261120'              # frozen worktree, import only
GRID = MAIN/'paper/notes/prior_pointiness_20261119/gent_grid_winner'
V2A = MAIN/'paper/notes/gauss_rf_autoresearch_20261121/runs/f1_b1024_u_1x'
DATA = MAIN/'data/lid_benchmarks_exact/benchmarks'
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))
sys.path.append(str(GRID))
from models import training                                  # noqa: E402
from experiments import fair_campaign as fc                  # noqa: E402
from datasets.registry import load_split                     # noqa: E402
from safe_noise import safe_gent_noise                       # noqa: E402

N, STEPS, SEED = 5000, 200, 20261121
TASKS = [('spiral', 'e1/e1_spiral_pca/coefficients', 'spiral'),
         ('uniform', 'e2/e2_uniform_pca/coefficients', 'uniform'),
         ('exp', 'e6/e6_exp_pca/coefficients', 'exp'),
         ('crescent', 'e7/e7_crescent_moon_radius3.0/coefficients', 'crescent'),
         ('gaussian4', 'e8/e8_gaussian4_pca/coefficients', 'gaussian4'),
         ('spaghetti', 'e8/e8_spaghetti_pca/coefficients', 'spaghetti'),
         ('sphere4', 'e8/e8_sphere4_pca/coefficients', 'sphere4')]
SOURCES = [('b2_n2.5', 'β=2, ν=2.5'), ('b2_n3', 'β=2, ν=3'), ('b2_n5', 'β=2, ν=5'), ('b2_ninf', 'β=2, ν=∞ (Gaussian)'),
           ('b8_n5', 'β=8, ν=5'), ('b8_ninf', 'β=8, ν=∞'), ('binf_ninf', 'ball (β=ν=∞)')]
SOURCE_TASKS = ['spiral', 'gaussian4']
CENTRES = np.array([[3., 3.], [-3., -3.], [3., -3.], [-3., 3.]])
# main pair is always coords (0, 1); second view per task
SECOND = {'spiral': ('phase', None, None, 'phase: angle − 1/r² (data: 0)'),
          'uniform': ('pair', (18, 19), None, 'coords 18, 19'),
          'exp': ('pair', (1, 2), None, 'coords 1, 2'),
          'crescent': ('pair', (0, 2), None, 'coords 0, 2'),
          'gaussian4': ('pair', (0, 1), (-3.15, -2.85, 2.85, 3.15), 'narrow comp. (σ=1/27)'),
          'spaghetti': ('curvedist', None, None, 'log10 dist. to curve'),
          'sphere4': ('radial', None, None, 'dist. to centre / radius')}
T_BINS = [1, 2, 4, 8, 16, 32, 100]          # spiral: bins of the curve parameter t = 1/r


def tag(key):
    return key.replace('/', '__')


def load_data(key):
    _, cells = fc.inventory()
    c = next(x for x in cells if x.key == key)
    out = {}
    for split in ('train', 'test'):
        ld = load_split(DATA, fc.dataset_spec(c), split, representation=c.representation, mmap_mode='r')
        out[split] = np.asarray(ld.features).reshape(len(ld.features), -1).astype(np.float64)
    return out['train'], out['test']


def load_grid(cell_dir, key):
    res = training.load_checkpoint(GRID/'runs'/cell_dir/'seed0'/tag(key)/'model.pt', device='cuda')
    return res.model.eval(), np.asarray(res.normalization_mean, dtype=np.float64).reshape(-1), float(res.normalization_scale)


def load_v2a(short, key):
    model, mean, scale = load_grid('b2_ninf', key)             # template: grid seed-0 result (same normalisation)
    ck = torch.load(V2A/f'b1024_u_1x__{short}__s0'/'model.pt', map_location='cuda', weights_only=False)
    assert ck['canonical_arch'], 'v2a uses the grid architecture'
    model.load_state_dict(ck['ema'], strict=True)
    return model.eval(), mean, scale


def source_noise(model, d):
    g = torch.Generator(device='cuda').manual_seed(SEED)
    gauss = torch.randn((N, d), device='cuda', dtype=torch.float32, generator=g)
    return safe_gent_noise(gauss, float(model.beta), float(model.nu), g)


@torch.no_grad()
def integrate(model, z, steps):
    lam = np.concatenate([np.logspace(np.log10(999.), -4., steps), [0.]])
    t = 1/(1+lam)
    y = (1-t[0])*z
    v = lambda y_, s: model(y_, torch.full((len(y_),), 999.*s, device=y_.device, dtype=y_.dtype))
    for t0, t1 in zip(t[:-1].tolist(), t[1:].tolist()):
        h = t1-t0
        k1 = v(y, t0)
        k2 = v(y+h*k1, t1)
        y = y+.5*h*(k1+k2)
    return y.double().cpu().numpy()


def sample(model, mean, scale, d, steps):
    z = source_noise(model, d)
    return integrate(model, z, steps)*scale+mean


def task_info(train):
    off = np.where(np.abs(train).max(0) == 0)[0]
    mu = train.mean(0)
    rmax = float(np.linalg.norm(train-mu, axis=1).max())
    return dict(off=off, mu=mu, rmax=rmax)


def stats(x, short, info):
    fin = np.isfinite(x).all(1)
    xf = x[fin]
    st = dict(n=int(len(x)), nonfinite=int((~fin).sum()))
    st['rms_off'] = float(np.sqrt(np.mean(xf[:, info['off']]**2))) if len(info['off']) else 0.
    no = np.linalg.norm(xf[:, info['off']], axis=1)
    st['off_norm_q50_q99_max'] = [float(np.median(no)), float(np.quantile(no, .99)), float(no.max())]
    rad = np.linalg.norm(xf-info['mu'], axis=1)
    st['beyond_rmax'] = float(np.mean(rad > info['rmax']))
    st['max_radius_over_rmax'] = float(rad.max()/info['rmax'])
    if short in ('gaussian4', 'sphere4'):
        comp = assign(xf)
        st['shares'] = [float(np.mean(comp == k)) for k in range(4)]
    if short == 'gaussian4':      # per-coordinate rms around the own centre over the 5 active coords; truth 3**-k
        c5 = np.zeros((len(xf), 5)); c5[:, :2] = CENTRES[comp]
        st['comp_rms_per_coord'] = [float(np.sqrt(np.mean((xf[comp == k, :5]-c5[comp == k])**2))) for k in range(4)]
        st['comp_robust_sigma'] = [float(1.4826*np.median(np.abs(xf[comp == k, :5]-c5[comp == k]))) for k in range(4)]
        st['comp_far_count'] = [int((np.abs(xf[comp == k, :5]-c5[comp == k]).max(1) > 6*3.0**-k).sum()) for k in range(4)]
    if short == 'sphere4':
        ratio = sphere_ratio(xf)
        st['sphere_radial_dev_median'] = float(np.median(np.abs(ratio-1)))
        st['sphere_radial_dev_median_by_comp'] = [float(np.median(np.abs(ratio[comp == k]-1))) for k in range(4)]
    if short == 'spiral':
        t, res = spiral_phase(xf)
        st['spiral_phase_abs_median_by_t'] = {f'{a}-{b}': float(np.median(np.abs(res[(t >= a) & (t < b)])))
                                              if ((t >= a) & (t < b)).any() else None
                                              for a, b in zip(T_BINS[:-1], T_BINS[1:])}
        st['spiral_share_by_t'] = {f'{a}-{b}': float(np.mean((t >= a) & (t < b))) for a, b in zip(T_BINS[:-1], T_BINS[1:])}
    if short == 'spaghetti':
        d = spaghetti_dist(xf)
        st['curve_dist_q50_q99'] = [float(np.median(d)), float(np.quantile(d, .99))]
    return st


def spiral_phase(x):
    """t = 1/r and the wrapped residual of the angle: on the true spiral x0 = r sin(1/r**2), x1 = r cos(1/r**2)."""
    r = np.hypot(x[:, 0], x[:, 1])
    phi = np.arctan2(x[:, 0], x[:, 1])
    res = np.angle(np.exp(1j*(phi-1/r**2)))
    return 1/r, res


def spaghetti_dist(x, M=20000, sub=400, chunk=500):
    """Euclidean distance (all 30 coords) to the curve theta -> (sin(2 theta), ..., sin(21 theta), 0, ..., 0)."""
    k = np.arange(2, 22, dtype=np.float64)
    th = np.linspace(0, 2*np.pi, M, endpoint=False); dth = th[1]
    S = np.sin(np.outer(th, k)); S2 = (S**2).sum(1)
    on, off2 = x[:, :20], (x[:, 20:]**2).sum(1)
    out = np.empty(len(x))
    for i in range(0, len(x), chunk):
        o = on[i:i+chunk]
        idx = np.argmin(S2[None]-2*o@S.T, axis=1)
        loc = th[idx][:, None]+np.linspace(-1.5, 1.5, sub)[None]*dth
        d2 = ((o[:, None, :]-np.sin(loc[..., None]*k))**2).sum(-1).min(1)
        out[i:i+chunk] = np.sqrt(d2+off2[i:i+chunk])
    return out


def assign(x):
    s0, s1 = x[:, 0] >= 0, x[:, 1] >= 0
    return np.where(s0 & s1, 0, np.where(~s0 & ~s1, 1, np.where(s0 & ~s1, 2, 3)))


def sphere_ratio(x):
    comp = assign(x)
    c6 = np.zeros((len(x), 6)); c6[:, :2] = CENTRES[comp]
    return np.linalg.norm(x[:, :6]-c6, axis=1)/(3.0/3.0**comp)


def run_sampling():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    samples, report = {}, {}
    for short, key, _ in TASKS:
        train, test = load_data(key)
        info = task_info(train)
        rep = dict(off_coords=info['off'].tolist(), rmax_train=info['rmax'], data_test=stats(test, short, info),
                   data_active_rms=float(np.sqrt(np.mean((train[:20000]-info['mu'])[:, np.setdiff1d(np.arange(30), info['off'])]**2))),
                   models={})
        if short in ('gaussian4', 'sphere4'):
            rep['data_train_shares'] = [float(np.mean(assign(train) == k)) for k in range(4)]
        models = [('grid', lambda: load_grid('b2_ninf', key)), ('v2a', lambda: load_v2a(short, key))]
        if short in SOURCE_TASKS:
            models += [(c, (lambda c=c: load_grid(c, key))) for c, _ in SOURCES if c != 'b2_ninf']
        for name, loader in models:
            model, mean, scale = loader()
            x1 = sample(model, mean, scale, train.shape[1], STEPS)
            x2 = sample(model, mean, scale, train.shape[1], 2*STEPS)
            s1, s2 = stats(x1, short, info), stats(x2, short, info)
            shift = np.linalg.norm(x1-x2, axis=1)
            shift = shift[np.isfinite(shift)]
            s1['step_check'] = dict(steps=2*STEPS, rms_off=s2['rms_off'], beyond_rmax=s2['beyond_rmax'],
                                    shares=s2.get('shares'), off_norm_q50_q99_max=s2['off_norm_q50_q99_max'],
                                    spiral_phase=s2.get('spiral_phase_abs_median_by_t'),
                                    curve_dist=s2.get('curve_dist_q50_q99'), shift_median=float(np.median(shift)),
                                    shift_p99=float(np.quantile(shift, .99)), shift_max=float(shift.max()))
            s1['beta_nu'] = [float(model.beta), float(model.nu)]
            s1['norm_scale'] = scale
            rep['models'][name] = s1
            samples[f'{short}|{name}'] = x1.astype(np.float32)
            sc = s1['step_check']
            print(f"{short:9s} {name:9s} β,ν={s1['beta_nu']} rms_off {s1['rms_off']:.4g} (x{2*STEPS}: {sc['rms_off']:.4g}) "
                  f"beyond {s1['beyond_rmax']:.4f} ({sc['beyond_rmax']:.4f}) shares {s1.get('shares')} "
                  f"shift med {sc['shift_median']:.3g} p99 {sc['shift_p99']:.3g} max {sc['shift_max']:.3g} "
                  f"nonfinite {s1['nonfinite']}", flush=True)
            del model
        report[short] = rep
    np.savez_compressed(OUT/'samples.npz', **samples)
    (OUT/'stats.json').write_text(json.dumps(report, indent=1, ensure_ascii=False))


# ------------------------------------------------------------------------------------------------- plotting
def limits(pts, pad=.12):
    lo, hi = pts.min(0), pts.max(0)
    c, w = (lo+hi)/2, (hi-lo).max()*(1+2*pad)/2
    return (c[0]-w, c[0]+w, c[1]-w, c[1]+w)


def frame_out(x, i, j, lim):
    return int(((x[:, i] < lim[0]) | (x[:, i] > lim[1]) | (x[:, j] < lim[2]) | (x[:, j] > lim[3])).sum())


def small(ax):
    ax.tick_params(labelsize=5.5, length=2, pad=1)


def scatter(ax, x, i, j, lim, color, bg=None, s=1.5, alpha=.35):
    if bg is not None:
        ax.scatter(bg[:, i], bg[:, j], s=1.5, c='0.82', alpha=.6, lw=0, rasterized=True)
    ax.scatter(x[:, i], x[:, j], s=s, color=color, alpha=alpha, lw=0, rasterized=True)
    ax.set_xlim(lim[0], lim[1]); ax.set_ylim(lim[2], lim[3])
    ax.set_aspect('equal', adjustable='box')
    small(ax)


def log_hist(ax, values, bins, color):
    ax.hist(np.log10(np.maximum(values, 1e-12)), bins=bins, color=color, alpha=.85)
    ax.set_xlim(bins[0], bins[-1]); ax.set_yticks([]); small(ax)


def draw_block(fig, spec, vertical, x, short, info, test, color, title, bins, is_data, ratio=(2, 1)):
    if vertical:
        gs = GridSpecFromSubplotSpec(2, 2, subplot_spec=spec, height_ratios=ratio, hspace=.3, wspace=.3)
        a_main, a_sec, a_off = fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    else:
        gs = GridSpecFromSubplotSpec(2, 2, subplot_spec=spec, width_ratios=ratio, hspace=.5, wspace=.12)
        a_main, a_sec, a_off = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
    lim = info['lim_main']
    fin = x[np.isfinite(x).all(1)]
    s_main, al = (3, .6) if is_data else (1.5, .35)
    scatter(a_main, fin, 0, 1, lim, color, None if is_data else test, s=s_main, alpha=al)
    out = frame_out(fin, 0, 1, lim)
    a_main.set_title(title + (f', outside frame {out}' if not is_data else ''), fontsize=7)
    a_main.set_xlabel('coord 0', fontsize=6, labelpad=1); a_main.set_ylabel('coord 1', fontsize=6, labelpad=1)
    kind, pair, zoom, label = SECOND[short]
    a_sec.set_title(label, fontsize=6, pad=2)
    if kind == 'pair':
        lim2 = zoom if zoom is not None else info['lim_sec']
        scatter(a_sec, fin, pair[0], pair[1], lim2, color, None if is_data else test, s=s_main, alpha=al)
    elif kind == 'phase':
        t, res = spiral_phase(fin)
        a_sec.scatter(np.clip(t, .8, 150), res, s=1 if not is_data else 2, color=color, alpha=.35 if not is_data else .6,
                      lw=0, rasterized=True)
        a_sec.set_xscale('log'); a_sec.set_xlim(.8, 150); a_sec.set_ylim(-np.pi, np.pi)
        a_sec.set_yticks([-3, 0, 3]); a_sec.set_xlabel('t = 1/r', fontsize=5.5, labelpad=0); small(a_sec)
    elif kind == 'radial':
        if is_data:
            a_sec.axvline(1.0, color=color, lw=1.5); a_sec.set_yticks([])
        else:
            a_sec.hist(sphere_ratio(fin), bins=np.linspace(0, 2.5, 61), color=color, alpha=.85)
            a_sec.axvline(1.0, color='0.3', lw=.6, ls='--'); a_sec.set_yticks([])
        a_sec.set_xlim(0, 2.5); small(a_sec)
    elif kind == 'curvedist':
        if is_data:
            a_sec.text(.5, .5, f'data: on the curve\n(median {np.median(spaghetti_dist(fin)):.0e},\nsearch precision)',
                       ha='center', va='center', fontsize=6, transform=a_sec.transAxes)
            a_sec.set_xticks([]); a_sec.set_yticks([])
        else:
            log_hist(a_sec, spaghetti_dist(fin), bins['curve'], color)
    k = len(info['off'])
    if is_data:
        a_off.text(.5, .5, f'x_off: {k} of 30\ncoordinates,\nall exactly 0', ha='center', va='center',
                   fontsize=6, transform=a_off.transAxes)
        a_off.set_xticks([]); a_off.set_yticks([])
    else:
        log_hist(a_off, np.linalg.norm(fin[:, info['off']], axis=1), bins['off'], color)
        a_off.set_title(f'log10 ‖x_off‖ ({k} coords)', fontsize=6, pad=2)


def shared_bins(arrays):
    lo = min(np.quantile(np.log10(np.maximum(a, 1e-12)), .002) for a in arrays)
    hi = max(np.quantile(np.log10(np.maximum(a, 1e-12)), .998) for a in arrays)
    return np.linspace(lo-.1, hi+.1, 50)


def row_info(short, train, xs):
    info = task_info(train)
    info['lim_main'] = limits(train[:20000][:, [0, 1]])
    kind, pair, zoom, _ = SECOND[short]
    if kind == 'pair' and zoom is None:
        info['lim_sec'] = limits(train[:20000][:, list(pair)])
    fins = [x[np.isfinite(x).all(1)] for x in xs]
    bins = dict(off=shared_bins([np.linalg.norm(f[:, info['off']], axis=1) for f in fins]))
    if kind == 'curvedist':
        bins['curve'] = shared_bins([spaghetti_dist(f) for f in fins])
    return info, bins


def fmt_title(name, st):
    t = f'{name}\noff rms {st["rms_off"]:.2g}, beyond Rmax {100*st["beyond_rmax"]:.2f}%'
    if 'shares' in st:
        t += '\nshares ' + ' / '.join(f'{100*s:.1f}' for s in st['shares']) + ' %'
    return t


def data_title(rus, rep_):
    t = f'{rus}: data (1000 test)\nRmax = {rep_["rmax_train"]:.3g}'
    if 'data_train_shares' in rep_:
        t += '\nshares (test) ' + ' / '.join(f'{100*s:.1f}' for s in rep_['data_test']['shares']) + ' %'
    return t


def plot_fig1(samples, report):
    cols = plt.cm.viridis([0.02, 0.38, 0.68])
    fig = plt.figure(figsize=(15.5, 3.2*len(TASKS)+.9))
    outer = fig.add_gridspec(len(TASKS), 3, left=.035, right=.99, top=.94, bottom=.012, hspace=.45, wspace=.13)
    for r, (short, key, rus) in enumerate(TASKS):
        train, test = load_data(key)
        xg, xv = samples[f'{short}|grid'], samples[f'{short}|v2a']
        info, bins = row_info(short, train, [xg, xv])
        draw_block(fig, outer[r, 0], False, test, short, info, test, cols[0], data_title(rus, report[short]), bins, True)
        draw_block(fig, outer[r, 1], False, xg, short, info, test, cols[1],
                   fmt_title('grid: Gaussian, batch 4096, 70k steps', report[short]['models']['grid']), bins, False)
        draw_block(fig, outer[r, 2], False, xv, short, info, test, cols[2],
                   fmt_title('v2a: batch 1024, 189k steps', report[short]['models']['v2a']), bins, False)
    fig.suptitle('Samples of Gaussian rectified-flow models: grid (β=2, ν=∞) vs recipe v2a. Seed 0, EMA at the last '
                 'step, 5000 points, Heun 200 steps in log λ; grey under the model points: 1000 test points.\n'
                 'Right of each panel: a second view and a histogram of log10 of the norm of x_off, the coordinates that are '
                 'exactly 0 in the data (one scale per row).\n"off rms": root-mean-square level of x_off (data: 0); "beyond Rmax": '
                 'fraction of points farther from the centre than the farthest of the 100 000 training points; shares: per component 0..3 '
                 '(truth 25 %).', fontsize=8.5, y=.995)
    fig.savefig(OUT/'samples_gauss_vs_v2a.png', dpi=120)
    plt.close(fig)


def plot_fig2(samples, report):
    cols = plt.cm.viridis(np.linspace(0.12, 0.88, len(SOURCES)))
    fig = plt.figure(figsize=(23, 10.4))
    outer = fig.add_gridspec(2, len(SOURCES)+1, left=.02, right=.995, top=.87, bottom=.02, hspace=.34, wspace=.17)
    for r, short in enumerate(SOURCE_TASKS):
        key, rus = next((k, ru) for s, k, ru in TASKS if s == short)
        train, test = load_data(key)
        names = ['grid' if c == 'b2_ninf' else c for c, _ in SOURCES]
        xs = [samples[f'{short}|{n}'] for n in names]
        info, bins = row_info(short, train, xs)
        draw_block(fig, outer[r, 0], True, test, short, info, test, plt.cm.viridis(0.0), data_title(rus, report[short]),
                   bins, True)
        for c, ((cell, lab), n, x) in enumerate(zip(SOURCES, names, xs)):
            draw_block(fig, outer[r, c+1], True, x, short, info, test, cols[c], fmt_title(lab, report[short]['models'][n]),
                       bins, False)
    fig.suptitle('Noise sources: models of the β × ν grid (seed 0, 70k steps, batch 4096); Z drawn from the kernel of each model '
                 '(same directions, different radii); 5000 points, Heun 200 steps in log λ. Grey: test '
                 'data.\nBelow each panel: a second view and a histogram of log10 of the norm of x_off, the coordinates that are '
                 'exactly 0 in the data (one scale per row). "beyond Rmax": fraction of points farther from the centre than the farthest training '
                 'point.', fontsize=10)
    fig.savefig(OUT/'samples_sources_spiral_gaussian4.png', dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--resample', action='store_true')
    a = ap.parse_args()
    if a.resample or not (OUT/'samples.npz').is_file():
        run_sampling()
    with np.load(OUT/'samples.npz') as z:
        samples = {k: z[k].astype(np.float64) for k in z.files}
    report = json.loads((OUT/'stats.json').read_text())
    plot_fig1(samples, report)
    plot_fig2(samples, report)
    print(OUT/'samples_gauss_vs_v2a.png')
    print(OUT/'samples_sources_spiral_gaussian4.png')


if __name__ == '__main__':
    main()
