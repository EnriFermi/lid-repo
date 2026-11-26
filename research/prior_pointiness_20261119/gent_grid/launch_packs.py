"""Run benchmark cells as packs (run_pack.py), P pack processes at a time on GPU 0; print a summary at the end.

Jobs are (task, source, seed): source = generalized-t beta:nu from --specs, or plain rectified_flow (--rf).
Order: seed-major, then source, then task; consecutive jobs are cut into packs of at most --pack-size.
Output layout matches launch.py / the seed pilot, so the analysis scripts read both:
  <output>/b{beta}_n{nu}/seed{s}/<task>   or   <output>/rectified_flow/seed{s}/<task>
Completed cells are skipped; an existing incomplete cell directory is reported and left untouched.

  /home/coder/project/lid-repo/.venv/bin/python launch_packs.py --specs 2:3,2:inf,8:3,8:inf,inf:inf \
      --seeds 0-2 --pack-size 105 --parallel 2 --output runs_packed
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
MAIN = HERE.parents[3]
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--specs', default='', help='comma list of beta:nu')
    p.add_argument('--rf', action='store_true', help='plain rectified_flow jobs')
    p.add_argument('--seeds', required=True); p.add_argument('--pack-size', type=int, default=105)
    p.add_argument('--parallel', type=int, default=2); p.add_argument('--post-workers', type=int, default=8)
    p.add_argument('--output', type=Path, required=True); p.add_argument('--label', default='packed cells')
    a = p.parse_args()
    out = a.output if a.output.is_absolute() else HERE/a.output
    sources = ([dict(variant='rectified_flow')] if a.rf else []) + \
        [dict(beta=b, nu=n) for b, n in (s.split(':') for s in a.specs.split(',') if s)]
    if not sources:
        raise ValueError('give --specs and/or --rf')
    jobs, failed = [], []
    for s in seeds(a.seeds):
        for src in sources:
            name = 'rectified_flow' if 'variant' in src else f"b{src['beta']}_n{src['nu']}"
            for cell in CELLS:
                d = out/name/f'seed{s}'/cell.replace('/', '__')
                if done(d):
                    continue
                if d.exists():
                    failed.append(str(d)); print(json.dumps(dict(skipped=str(d), reason='incomplete dir exists')), flush=True)
                    continue
                jobs.append(dict(cell=cell, seed=s, output=str(d), **src))
    packs = [jobs[i:i+a.pack_size] for i in range(0, len(jobs), a.pack_size)]
    for pk in packs:                                          # one native variant per pack
        if len({'variant' in j for j in pk}) != 1:
            raise ValueError('a pack mixes rectified_flow and generalized-t jobs; use separate launches')
    (out/'packs').mkdir(parents=True, exist_ok=True); (out/'logs').mkdir(parents=True, exist_ok=True)
    stamp = time.strftime('%Y%m%dT%H%M%S')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', CUBLAS_WORKSPACE_CONFIG=':4096:8', OMP_NUM_THREADS='2')
    pending, running, start, total = list(enumerate(packs)), {}, time.time(), len(jobs)
    while pending or running:
        for i, (proc, t0) in list(running.items()):
            if proc.poll() is not None:
                running.pop(i)
                bad = [j['output'] for j in packs[i] if not done(Path(j['output']))]
                failed += bad
                print(json.dumps(dict(finished_pack=i, size=len(packs[i]), failed=len(bad),
                                      minutes=round((time.time()-t0)/60, 1))), flush=True)
        while pending and len(running) < a.parallel:
            i, pk = pending.pop(0)
            spec = out/'packs'/f'{stamp}_pack{i:03d}.json'
            spec.write_text(json.dumps(pk, indent=1))
            for j in pk:
                Path(j['output']).parent.mkdir(parents=True, exist_ok=True)
            log = (out/'logs'/f'{stamp}_pack{i:03d}.log').open('w')
            cmd = [sys.executable, str(HERE/'run_pack.py'), '--code-root', str(CODE), '--jobs', str(spec),
                   '--canonical-root', str(DATA), '--post-workers', str(a.post_workers)]
            running[i] = (subprocess.Popen(cmd, cwd=CODE, env=env, stdout=log, stderr=subprocess.STDOUT), time.time())
            print(json.dumps(dict(started_pack=i, size=len(pk), first=pk[0]['output'])), flush=True)
        time.sleep(15)
    msg = (f"LID {a.label}: {total-len(failed)}/{total} cells complete in {len(packs)} packs, "
           f"{len(failed)} failed, {(time.time()-start)/3600:.2f} h")
    print(msg, flush=True)


if __name__ == '__main__':
    main()
