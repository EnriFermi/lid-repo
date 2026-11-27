"""Read-only scientific replay; writes only this new report's artifacts."""
from pathlib import Path
import csv
import hashlib
import json
import os
import math
import numpy as np

# Layout: ROOT holds notes/, lid-estimation-generalization/ and paper/ (the original working tree).
# Override with LID_PAPER_ROOT; set LID_OUT_DIR to write artifacts elsewhere.
OUT = Path(os.environ.get('LID_OUT_DIR', Path(__file__).resolve().parent))
ROOT = Path(os.environ.get('LID_PAPER_ROOT', Path(__file__).resolve().parents[2]))
BASE = ROOT / 'lid-estimation-generalization/artifacts/response_full_20260907'
OLD = ROOT / 'notes/response_full_20260907'
os.environ.setdefault('MPLCONFIGDIR', str(OUT / '.matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HASHES = {}
CHECKS = []
NUMBERS = {}


def source(path):
    path = Path(path)
    HASHES[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return path


def js(path):
    return json.loads(source(path).read_text())


def arrays(path):
    with np.load(source(path), allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def close(name, actual, expected, tol=1e-9):
    error = float(np.max(np.abs(np.asarray(actual) - np.asarray(expected))))
    CHECKS.append(dict(name=name, max_abs_error=error, tolerance=tol,
                       passed=bool(np.isfinite(error) and error <= tol)))
    if not CHECKS[-1]['passed']:
        raise AssertionError(CHECKS[-1])


def table(name, columns, header, rows):
    lines = [r'\begin{tabularx}{\linewidth}{@{}' + columns + '@{}}',
             r'\toprule', header + r'\\', r'\midrule']
    lines += [' & '.join(row) + r'\\[4pt]' for row in rows]
    lines += [r'\bottomrule', r'\end{tabularx}']
    (OUT / name).write_text('\n'.join(lines) + '\n')


# All 36 frozen operating points: replay output composition and every test MAE.
selected = js(BASE / 'selected_full_test_coverage/coverage.json')
by_case = {}
for row in selected:
    case = row['case']
    if case not in by_case:
        by_case[case] = arrays(BASE / f'selected_full_test_coverage/{case}.npz')
    a = by_case[case]
    j = np.flatnonzero(a['source_scale_indices'] == row['selected_index']).item()
    close(case + '_selected_scale', a['scales'][j], row['selected_scale'], 0)
    b1, b2 = a['base_posterior'][j], a['posterior'][j]
    r1, r2 = a['base_response'][j], a['response'][j]
    if row['operator'] == 'one_pass':
        b, response = b1, r1
    elif row['operator'] == 'two_pass':
        b, response = b2, r2
    else:
        close(case + '_eta', a['frozen_eta_at_evaluated_scales'][j], row['eta'], 0)
        b, response = b1 + row['eta'] * (b2 - b1), r1 + row['eta'] * (r2 - r1)
    C = np.sum((b - a['test_queries'])**2, axis=-1) / row['selected_scale']**2
    value = response if row['readout'] == 'response' else response + C
    close(case + '_cached_' + row['operator'] + row['readout'], value,
          a[row['operator'] + '_' + row['readout']], 1e-11)
    err = np.abs(value - row['true_dimension'])
    for key, ids in [('all1000_mae', np.arange(1000)),
                     ('old256_mae', a['original_query_ids']),
                     ('additional744_mae', a['additional_query_ids'])]:
        close(case + '_' + key, err[ids].mean(), row[key], 1e-11)

index = {(r['case'], r['operator'], r['readout']): r for r in selected}
for readout in ('full', 'response'):
    rows = []
    for law, title, d in [('spaghetti', 'Spaghetti', 1), ('exp', 'Exp', 2), ('spiral', 'Spiral', 1)]:
        for head, head_name in [('posterior', 'direct output'), ('noise', 'noise output')]:
            cells = [rf'\shortstack[l]{{{title}, $d={d}$\\{head_name}}}']
            for op in ('one_pass', 'two_pass', 'residual'):
                r = index[(f'vp_{law}_{head}', op, readout)]
                edge = '^*' if r['at_grid_boundary'] else ''
                text = f"{r['all1000_mae']:.4f}" + rf"\\{{\scriptsize $\lambda={r['selected_scale']:.4f}{edge}$}}"
                if op == 'residual':
                    text += rf"\\{{\scriptsize $\eta={r['eta']:.4f}$}}"
                cells.append(r'\shortstack[r]{' + text + '}')
            rows.append(cells)
    table(f'selected_{readout}.tex', 'Lrrr',
          r'VP model & One pass & Two passes & Fitted step', rows)
NUMBERS['selected'] = selected

# Pointwise atlas: all 135 rows, not just examples chosen for the text.
atlas = js(OLD / 'error_atlas/all_scales.json')
atlas_arrays = {}
for row in atlas:
    name = row['series']
    if name not in atlas_arrays:
        atlas_arrays[name] = arrays(OLD / f'error_atlas/{name}.npz')
    a = atlas_arrays[name]
    j = np.flatnonzero(a['scales'] == row['scale']).item()
    R, C, R0, C0 = [a[key][j] for key in ('response', 'correction', 'oracle_response', 'oracle_correction')]
    close(name + '_full', a['full'][j], R + C)
    close(name + '_oracle_full', a['oracle_full'][j], R0 + C0)
    close(name + '_C_error_split', C-C0, a['cross'][j]+a['error_energy'][j], 2e-8)
    close(name + '_error_energy', a['error_energy'][j],
          np.square(a['posterior_error'][j]).sum(-1)/row['scale']**2, 2e-8)
    metrics = dict(response_mean=R.mean(), correction_mean=C.mean(),
                   response_model_mae=np.abs(R-R0).mean(), correction_model_mae=np.abs(C-C0).mean(),
                   response_d_mae=np.abs(R-row['d']).mean(), full_d_mae=np.abs(R+C-row['d']).mean(),
                   oracle_response_d_mae=np.abs(R0-row['d']).mean(),
                   oracle_full_d_mae=np.abs(R0+C0-row['d']).mean(),
                   algebraic_replace_C_only_d_mae=np.abs(R+C0-row['d']).mean())
    for key, val in metrics.items():
        close(name + '_' + key, val, row[key], 2e-8)
NUMBERS['atlas'] = atlas

# Three-law same-scale two-pass comparison.
composition = js(BASE / 'two_pass_composition/summary.json')
rows = []
for law, title in [('spaghetti', 'Spaghetti'), ('exp', 'Exp'), ('spiral', 'Spiral')]:
    case = 'vp_' + law + '_posterior'
    a = arrays(BASE / f'two_pass_composition/{case}.npz')
    own = [r for r in composition if r['case'] == case]
    for r in own:
        j = np.flatnonzero(a['scales'] == r['scale']).item()
        for prefix, label in [('base_', 'base'), ('', 'composed')]:
            for key in ('response', 'correction'):
                close(case + '_' + prefix + key, a[prefix+key][j].mean(), r[label+'_'+key+'_mean'])
            d = 2 if law == 'exp' else 1
            close(case + '_' + prefix + 'mae', np.abs(a[prefix+'full'][j]-d).mean(), r[label+'_full_d_mae'])
    r = next(r for r in own if r['scale'] == .01)
    rows.append([title] + [rf"${r['base_'+key]:.4f}\to {r['composed_'+key]:.4f}$"
                          for key in ('response_mean', 'correction_mean', 'full_d_mae')])
table('composition.tex', 'Lrrr', r'Data & Mean $\widehat R$ & Mean $\widehat C$ & Full MAE', rows)
NUMBERS['composition'] = composition

# Temporal correction: replay the exact variance identity from saved predictions.
rows = []
for law, title in [('spaghetti', 'Spaghetti'), ('exp', 'Exp')]:
    summary = js(BASE / f've_{law}_refinement/temporal_metrics.json')
    for arm, lr in [('original_lr', '0.001'), ('low_lr', '0.00002')]:
        a = arrays(BASE / f've_{law}_refinement/{arm}_temporal.npz')
        mean_b = a['posterior'].mean(0)
        var = np.square(a['posterior']-mean_b[None]).sum(-1).mean(0)/a['scales'][:,None]**2
        close(law+arm+'_temporal_mean', mean_b, a['mean_function_posterior'])
        close(law+arm+'_temporal_variance', var, a['posterior_variation'])
        close(law+arm+'_C_identity', a['correction_original'].mean(0), a['mean_function_correction']+var)
        r = next(r for r in summary if r['arm'] == arm and r['lambda'] == .01)
        close(law+arm+'_V_summary', var[0].mean(), r['posterior_variation'])
        rows.append([title, lr, f"{r['mean_snapshot_correction']:.5f}",
                     f"{r['mean_function_correction']:.5f}", f"{r['posterior_variation']:.5f}"])
table('temporal.tex', 'Lrrrr', r'Data & LR & Mean $\widehat C_t$ & $C[\bar b]$ & $\overline V$', rows)
NUMBERS['temporal'] = rows

# Moment continuation: replay actual test/validation arrays at frozen selections.
moment_rows = list(csv.DictReader(source(ROOT/'notes/response_full_moment_20260907/selected_metrics.csv').open()))
moment_index = {}
for law in ('exp','spiral'):
    fixture = arrays(BASE/f'moment_regularization_v1/evaluation_{law}/fixture.npz')
    for state in ('control_average', 'moment_average'):
        a = arrays(BASE/f'moment_regularization_v1/evaluation_{law}/{state}.npz')
        for split in ('test','validation'):
            C = np.square(a[split+'_posterior']-fixture[split+'_queries'][None]).sum(-1)/a['scales'][:,None]**2
            close(law+state+split+'_C', C, a[split+'_correction'])
            close(law+state+split+'_F', a[split+'_response']+C, a[split+'_full'])
        for readout in ('response', 'full'):
            row = next(r for r in moment_rows if r['law'].lower()==law and r['state']==state and r['readout']==readout)
            j = int(row['selected_index']); d = int(row['dimension'])
            val_errors = np.abs(a['validation_'+readout]-d).mean(-1)
            close(law+state+readout+'_historical_selection', np.argmin(val_errors), j, 0)
            close(law+state+readout+'_test_mae', np.abs(a['test_'+readout][j]-d).mean(), float(row['test_mae']))
            moment_index[(law,state,readout)] = row
rows = []
for law, title in [('exp','Exp'),('spiral','Spiral')]:
    for readout, title_r in [('full','Full'),('response','Response')]:
        r1,r2 = [moment_index[(law,state,readout)] for state in ('control_average','moment_average')]
        rows.append([title, title_r, f"{float(r1['test_mae']):.6f}", f"{float(r2['test_mae']):.6f}",
                     f"{float(r1['selected_scale']):.6f}"])
        close(law+readout+'_coincident_not_forced_scales', float(r1['selected_scale']),float(r2['selected_scale']),0)
table('moment.tex', 'LLrrr', r'Data & Readout & FM only & FM + penalty & $\lambda$ of both', rows)
NUMBERS['moment'] = rows

# Reader figure: the exact and learned maps at the same physical points/scales.
a = arrays(OLD/'exp_learned_point_curves/curves.npz')
close('Exp_pointwise_F', a['full'], a['response']+a['correction'])
close('Exp_pointwise_oracle_F', a['oracle_full'], a['oracle_response']+a['oracle_correction'])
close('Exp_pointwise_C', a['correction'], np.square(a['posterior']-a['queries_canonical'][:,None,:]).sum(-1)/a['scales'][None,:]**2)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                     'axes.spines.right':False,'pdf.fonttype':42})
fig, axes = plt.subplots(2,3,figsize=(10.8,6.6),sharex=True,sharey=True,layout='constrained')
titles = [(0.,'Wide edge: u = 0'),(4.,'Interior: u = 4'),(7.5,'Thin region: u = 7.5')]
for col,(u,title) in enumerate(titles):
    j = np.flatnonzero(a['latent_u']==u).item()
    for row,prefix in enumerate(('oracle_','')):
        ax = axes[row,col]
        for key,label,color in [('response','Response R','#1769aa'),('correction','Correction C','#8642a8'),('full','Full = R + C','#cf6c14')]:
            ax.semilogx(a['scales'],a[prefix+key][j],label=label,color=color,lw=1.6)
        ax.axhline(2,color='.4',ls='--',lw=1,label='True d = 2')
        ax.set_title(title if row==0 else 'Trained VP network',fontsize=11)
        ax.set_ylim(0,3.25); ax.set_xlim(.01,1); ax.grid(alpha=.15)
        if row==1: ax.set_xlabel('λ: scale in model coordinates')
        if col==0: ax.set_ylabel('Exact posterior' if row==0 else 'Learned posterior')
handles,labels = axes[0,0].get_legend_handles_labels()
fig.legend(handles,labels,loc='outside lower center',ncol=4,frameon=False)
fig.savefig(OUT/'exp_exact_vs_learned.pdf',bbox_inches='tight')
fig.savefig(OUT/'exp_exact_vs_learned.png',dpi=160,bbox_inches='tight')
plt.close(fig)
NUMBERS['exp_point_examples'] = []
for u,scale in [(0.,.01),(4.,.1),(6.,.1),(7.5,.01)]:
    j = np.flatnonzero(a['latent_u']==u).item(); k=int(np.argmin(abs(a['scales']-scale)))
    NUMBERS['exp_point_examples'].append(dict(u=u,scale=float(a['scales'][k]),
        **{key:float(a[key][j,k]) for key in ('response','correction','full','oracle_response','oracle_correction','oracle_full')}))

# An exact identifiability counterexample used only as a limit on universal rules.
p=4/9; radius=math.sqrt(.6)/p
close('identifiability_variance', p*(1-p)*radius**2,.75)
close('identifiability_mean',p*radius,math.sqrt(.6))
close('identifiability_R',2*.75,1.5)
close('identifiability_C',math.sqrt(.6)**2,.6)

# Freeze all prior notes needed by the synthesis, without modifying them.
for folder in [OLD, ROOT/'notes/response_full_moment_20260907',
               ROOT/'notes/sphere_posterior_20260907', ROOT/'notes/lid_formula_guide_20260907',
               ROOT/'notes/fm_scheduler_cause_20260906']:
    for path in sorted(folder.glob('*.md')):
        source(path)
for path in [ROOT/'paper/eng/main.tex', OLD/'response_full_brief_ru.tex',
             OLD/'response_full_report_ru.tex', ROOT/'notes/lid_formula_guide_20260907/lid_formulas_intuition_ru.tex',
             ROOT/'notes/sphere_posterior_20260907/sphere_posterior_ru.tex',
             ROOT/'lid-estimation-generalization/experiments/response_full_training_20260907.py',
             ROOT/'lid-estimation-generalization/experiments/response_full_moment_training_20260907.py']:
    source(path)
for key,digest in HASHES.items():
    assert hashlib.sha256((ROOT/key).read_bytes()).hexdigest()==digest, key
report = dict(status='PASS', checks=len(CHECKS), selected_settings=len(selected),
              atlas_cells=len(atlas), old_sources_unchanged=True,
              scope='Saved-array replay and new presentation only; no model forward, fitting, training or stochastic sampling',
              details=CHECKS, input_sha256=HASHES)
(OUT/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
(OUT/'numbers.json').write_text(json.dumps(NUMBERS,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k not in ('details','input_sha256')},indent=2))
