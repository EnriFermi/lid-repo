"""Keep generalized-t grid cells running on GPU 0 next to any other run_cell.py jobs; print a summary at the end.

Jobs are (task, beta, nu, seed), seed-major, then grid cell, then task. A job starts only while the number
of run_cell.py processes on the machine (this launcher's and the seed pilot's) is below --max-gpu-procs,
so the GPU stays full without oversubscription. Completed cells are skipped; an existing incomplete cell
directory is reported as failed and left untouched.

  /home/coder/project/lid-repo/.venv/bin/python launch.py \
      --specs 2:inf,2:3,8:3,8:inf,inf:inf --seeds 0-2 --max-gpu-procs 18 --output runs
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
MAIN = HERE.parents[3]                                         # lid-repo main checkout (data lives here)
CODE = MAIN/'worktrees/lid-gent-flow-20261120'
DATA = MAIN/'data/lid_benchmarks_exact/benchmarks'
CELLS = ['e1/e1_spiral_pca/coefficients', 'e2/e2_uniform_pca/coefficients', 'e6/e6_exp_pca/coefficients',
         'e7/e7_crescent_moon_radius3.0/coefficients', 'e8/e8_gaussian4_pca/coefficients',
         'e8/e8_spaghetti_pca/coefficients', 'e8/e8_sphere4_pca/coefficients']


def seeds(text):
    a, _, b = text.partition('-')
    return list(range(int(a), int(b or a)+1))


def done(d):
    f = d/'complete.json'
    return f.is_file() and json.loads(f.read_text()).get('status') == 'complete'


def gpu_jobs():
    r = subprocess.run(['pgrep', '-fc', r'prior_pointiness_20261119/.*/run_cell\.py'], capture_output=True, text=True)
    return int(r.stdout.strip() or 0)


def cell_dir(out, beta, nu, seed, cell):
    return out/f"b{beta}_n{nu}"/f"seed{seed}"/cell.replace('/', '__')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--specs', required=True, help='comma list of beta:nu, e.g. 2:inf,8:3,inf:inf')
    p.add_argument('--seeds', required=True); p.add_argument('--max-gpu-procs', type=int, default=18)
    p.add_argument('--output', type=Path, required=True); p.add_argument('--label', default='gent grid')
    a = p.parse_args()
    out = a.output if a.output.is_absolute() else HERE/a.output
    (out/'logs').mkdir(parents=True, exist_ok=True)
    specs = [tuple(s.split(':')) for s in a.specs.split(',')]
    jobs = [(c, b, n, s) for s in seeds(a.seeds) for b, n in specs for c in CELLS]
    pending = [j for j in jobs if not done(cell_dir(out, j[1], j[2], j[3], j[0]))]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', CUBLAS_WORKSPACE_CONFIG=':4096:8', OMP_NUM_THREADS='2')
    running, failed, start = {}, [], time.time()
    while pending or running:
        for key, (proc, t0) in list(running.items()):
            if proc.poll() is not None:
                running.pop(key)
                ok = proc.returncode == 0 and done(cell_dir(out, key[1], key[2], key[3], key[0]))
                if not ok: failed.append(key)
                print(json.dumps(dict(finished=key[0], beta=key[1], nu=key[2], seed=key[3], ok=ok,
                                      minutes=round((time.time()-t0)/60, 1))), flush=True)
        while pending and gpu_jobs() < a.max_gpu_procs:
            cell, beta, nu, seed = key = pending.pop(0)
            d = cell_dir(out, beta, nu, seed, cell)
            if d.exists():
                failed.append(key)
                print(json.dumps(dict(skipped=cell, beta=beta, nu=nu, seed=seed, reason='incomplete dir exists')), flush=True)
                continue
            d.parent.mkdir(parents=True, exist_ok=True)
            log = (out/'logs'/f"b{beta}_n{nu}__seed{seed}__{cell.replace('/', '__')}.log").open('w')
            cmd = [sys.executable, str(HERE/'run_cell.py'), '--code-root', str(CODE), '--cell', cell,
                   '--beta', beta, '--nu', nu, '--seed', str(seed), '--canonical-root', str(DATA), '--output', str(d)]
            running[key] = (subprocess.Popen(cmd, cwd=CODE, env=env, stdout=log, stderr=subprocess.STDOUT), time.time())
            print(json.dumps(dict(started=cell, beta=beta, nu=nu, seed=seed)), flush=True)
            time.sleep(2)                                          # let pgrep see the new process
        time.sleep(10)
    msg = (f"LID {a.label} {a.specs} seeds {a.seeds}: {len(jobs)-len(failed)}/{len(jobs)} cells complete, "
           f"{len(failed)} failed, {(time.time()-start)/3600:.2f} h")
    print(msg, flush=True)


if __name__ == '__main__':
    main()
