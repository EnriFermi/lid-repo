"""Rebuild the Exp exact-versus-learned figure from the saved curves.

Reads notes/response_full_20260907/exp_learned_point_curves/curves.npz (under LID_PAPER_ROOT)
and writes exp_exact_vs_learned.pdf/.png into LID_OUT_DIR (default: this folder).
This is the figure section of build_evidence.py, without the other replay checks.
"""
from pathlib import Path
import os
import numpy as np

OUT = Path(os.environ.get('LID_OUT_DIR', Path(__file__).resolve().parent))
ROOT = Path(os.environ.get('LID_PAPER_ROOT', Path(__file__).resolve().parents[2]))
os.environ.setdefault('MPLCONFIGDIR', str(OUT / '.matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

with np.load(ROOT / 'notes/response_full_20260907/exp_learned_point_curves/curves.npz', allow_pickle=False) as data:
    a = {key: data[key] for key in data.files}


def close(actual, expected, tol=1e-9):
    assert float(np.max(np.abs(np.asarray(actual) - np.asarray(expected)))) <= tol


close(a['full'], a['response'] + a['correction'])
close(a['oracle_full'], a['oracle_response'] + a['oracle_correction'])
close(a['correction'], np.square(a['posterior'] - a['queries_canonical'][:, None, :]).sum(-1) / a['scales'][None, :]**2)

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False,
                     'axes.spines.right': False, 'pdf.fonttype': 42})
fig, axes = plt.subplots(2, 3, figsize=(10.8, 6.6), sharex=True, sharey=True, layout='constrained')
titles = [(0., 'Wide edge: u = 0'), (4., 'Interior: u = 4'), (7.5, 'Thin region: u = 7.5')]
for col, (u, title) in enumerate(titles):
    j = np.flatnonzero(a['latent_u'] == u).item()
    for row, prefix in enumerate(('oracle_', '')):
        ax = axes[row, col]
        for key, label, color in [('response', 'Response R', '#1769aa'), ('correction', 'Correction C', '#8642a8'),
                                  ('full', 'Full = R + C', '#cf6c14')]:
            ax.semilogx(a['scales'], a[prefix + key][j], label=label, color=color, lw=1.6)
        ax.axhline(2, color='.4', ls='--', lw=1, label='True d = 2')
        ax.set_title(title if row == 0 else 'Trained VP network', fontsize=11)
        ax.set_ylim(0, 3.25); ax.set_xlim(.01, 1); ax.grid(alpha=.15)
        if row == 1: ax.set_xlabel('λ: scale in model coordinates')
        if col == 0: ax.set_ylabel('Exact posterior' if row == 0 else 'Learned posterior')
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc='outside lower center', ncol=4, frameon=False)
fig.savefig(OUT / 'exp_exact_vs_learned.pdf', bbox_inches='tight')
fig.savefig(OUT / 'exp_exact_vs_learned.png', dpi=160, bbox_inches='tight')
