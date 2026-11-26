"""Tables from check2_<variant><suffix>.json: mean over seeds (min-max).
Usage: check2_summary.py [suffix] [steps] [variants...]   (default: '' 4000 and the seven 4000-step variants)."""
import json, sys, numpy as np
from pathlib import Path
H = Path(__file__).resolve().parent
SUF = sys.argv[1] if len(sys.argv) > 1 else ''; STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
V = sys.argv[3:] or ['fm', 'S', 'S_ivw', 'V', 'S_fd', 'U', 'naive']; L = ['0.02', '0.05', '0.1', '0.2', '0.5']
R = {v: json.load(open(H/f'check2_{v}{SUF}.json')) for v in V}
NS = {v: len(R[v]) for v in V}


def tab(title, f):
    print('\n' + title); print('variant   ' + ''.join(f'lam={l:<15s}' for l in L) + ' ms/step')
    for v in V:
        row = []
        for l in L:
            a = np.array([f(R[v][f'seed{s}'][l]) for s in range(NS[v])])
            row.append(f'{a.mean():.3f} ({a.min():.2f}-{a.max():.2f})'.ljust(19))
        print(f'{v:9s} ' + ''.join(row) + f" {np.mean([R[v][f'seed{s}']['train_seconds'] for s in range(NS[v])])*1000/STEPS:.1f}")


tab('clean-point trace MAE vs exact', lambda o: o['clean']['trace_mae'])
tab('clean-point model trace, mean over the 512 test points', lambda o: o['clean']['model_trace'])
tab('clean-point Full MAE vs exact', lambda o: o['clean']['full_mae'])
tab('on-shell trace MAE vs exact', lambda o: o['shell']['trace_mae'])
tab('on-shell q error E|q - q_exact|^2 / lam^2', lambda o: o['shell']['q_err'])
tab('Response head MAE vs exact trace, clean points', lambda o: o['clean']['head_mae'])
tab('Response head MAE vs exact trace, on-shell', lambda o: o['shell']['head_mae'])
tab('Stein readout (K = 32) MAE vs exact shell-average trace', lambda o: o['stein']['mae_vs_exact_shell_avg'])
tab('exact trace at clean points (same for all variants)', lambda o: o['clean']['exact_trace'])
tab('exact shell-average trace (same for all variants)', lambda o: o['stein']['exact_shell_avg_trace'])
