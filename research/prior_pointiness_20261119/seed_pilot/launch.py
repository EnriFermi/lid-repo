"""Keep K seed-override cells running on GPU 0; skip cells with a complete receipt; print a summary at the end.

  .venv/bin/python paper/notes/prior_pointiness_20261119/seed_pilot/launch.py --variant rectified_flow \
      --seeds 0-4 --slots 18 --output paper/notes/prior_pointiness_20261119/seed_pilot/runs
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
CELLS = ['e1/e1_spiral_pca/coefficients', 'e2/e2_uniform_pca/coefficients', 'e6/e6_exp_pca/coefficients',
         'e7/e7_crescent_moon_radius3.0/coefficients', 'e8/e8_gaussian4_pca/coefficients',
         'e8/e8_spaghetti_pca/coefficients', 'e8/e8_sphere4_pca/coefficients']


def seeds(text):
    a, _, b = text.partition('-')
    return list(range(int(a), int(b or a)+1))


def done(d):
    f = d/'complete.json'
    return f.is_file() and json.loads(f.read_text()).get('status') == 'complete'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--variant', required=True); p.add_argument('--seeds', required=True)
    p.add_argument('--slots', type=int, default=18); p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    out = a.output if a.output.is_absolute() else ROOT/a.output
    (out/'logs').mkdir(parents=True, exist_ok=True)
    jobs = [(c, s) for s in seeds(a.seeds) for c in CELLS]   # seed-major: every seed covers all tasks early
    pending = [(c, s) for c, s in jobs if not done(out/a.variant/f"seed{s}"/c.replace('/', '__'))]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', CUBLAS_WORKSPACE_CONFIG=':4096:8', OMP_NUM_THREADS='2')
    running, failed, start = {}, [], time.time()
    while pending or running:
        for key, (proc, t0) in list(running.items()):
            if proc.poll() is not None:
                running.pop(key)
                d = out/a.variant/f"seed{key[1]}"/key[0].replace('/', '__')
                ok = proc.returncode == 0 and done(d)
                if not ok: failed.append(key)
                print(json.dumps(dict(finished=key[0], seed=key[1], ok=ok, minutes=round((time.time()-t0)/60, 1))), flush=True)
        while pending and len(running) < a.slots:
            cell, seed = pending.pop(0)
            d = out/a.variant/f"seed{seed}"/cell.replace('/', '__')
            if d.exists():
                failed.append((cell, seed)); print(json.dumps(dict(skipped=cell, seed=seed, reason='incomplete dir exists')), flush=True); continue
            d.parent.mkdir(parents=True, exist_ok=True)
            log = (out/'logs'/f"{a.variant}__seed{seed}__{cell.replace('/', '__')}.log").open('w')
            cmd = [sys.executable, str(HERE/'run_cell.py'), '--variant', a.variant, '--cell', cell, '--seed', str(seed),
                   '--canonical-root', str(ROOT/'data/lid_benchmarks_exact/benchmarks'), '--output', str(d)]
            running[(cell, seed)] = (subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT), time.time())
            print(json.dumps(dict(started=cell, seed=seed)), flush=True)
        time.sleep(10)
    msg = (f"LID seed pilot {a.variant} seeds {a.seeds}: {len(jobs)-len(failed)}/{len(jobs)} cells complete, "
           f"{len(failed)} failed, {(time.time()-start)/3600:.2f} h")
    print(msg, flush=True)


if __name__ == '__main__':
    main()
