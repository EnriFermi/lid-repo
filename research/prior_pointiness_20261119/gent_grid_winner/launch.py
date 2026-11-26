"""Run this machine's share of the beta x nu winner grid: packs from plan.json, one training at a time, phase 2 behind,
with automatic per-pack retries.

For every pack of this machine (plan order), up to --retries phase-1 attempts:
  * complete cells are skipped;
  * a cell with a valid stage (<output>.pack_stage/pack_stage.json + model.pt) but no complete.json gets phase 2 only
    (its incomplete output dir is removed first);
  * a cell whose training produced non-finite losses (training/<rel>/train.json status non_finite*) is not retrained
    (same seed, same draws) and is reported as failed;
  * every other unfinished cell is (re)trained: its stale output and .pack_stage are removed here, its stale training
    dir by run_pack.py.
Phase 1 = run_pack.py --post-workers 0 (blocking, GPU). If it crashes or leaves cells unstaged, the crash is logged
(logs/crashes_<machine>.jsonl) and the pack is relaunched immediately for its unstaged cells, until --retries attempts
(counted across launcher restarts in logs/retries_<machine>.json); then the pack is marked exhausted
(launcher status 'exhausted') and the launcher moves on.
Phase 2 = --post-workers processes of run_pack.py --phase post, started in the background as soon as phase 1 ends;
a new phase 2 waits for the previous one (CPU budget). Cells whose phase 2 failed get further phase-2 attempts (also
limited by --retries) in up to --retries cleanup rounds after the first pass over the packs.
Before each phase 1 the free GPU memory (nvidia-smi) must exceed need_gib, else the launcher waits.
At the end: logs/done_<machine>.json (all cells complete or given up) for an external supervisor.

Status: logs/launcher_<machine>.json (every 30 s); logs: logs/<machine>_packNNN.log (phase 1, all attempts appended),
logs/<machine>_packNNN[r].postI.log (phase 2).

  python -B launch.py --plan plan.json --machine <name> --code-root <code> --data <data>    (normally via a restart supervisor, not included)
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent


def done(d):
    f = d/'complete.json'
    try:
        return f.is_file() and json.loads(f.read_text()).get('status') == 'complete'
    except (OSError, ValueError):
        return False


def staged(job):
    s = Path(job['output']+'.pack_stage')
    return (s/'pack_stage.json').is_file() and (s/'model.pt').is_file()


def nonfinite(job):
    f = Path(job['train_dir'])/'train.json'
    try:
        return f.is_file() and str(json.loads(f.read_text()).get('status', '')).startswith('non_finite')
    except (OSError, ValueError):
        return False


def free_gib():
    out = subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits', '-i', '0'],
                         capture_output=True, text=True, check=True).stdout
    return float(out.split()[0])/1024


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--plan', type=Path, default=HERE/'plan.json'); p.add_argument('--machine', required=True)
    p.add_argument('--root', type=Path, default=HERE, help='this machine\'s gent_grid_winner folder')
    p.add_argument('--code-root', type=Path, required=True); p.add_argument('--data', type=Path, required=True)
    p.add_argument('--python', default=sys.executable)
    p.add_argument('--post-workers', type=int, default=6); p.add_argument('--need-gib', type=float)
    p.add_argument('--ckpt-every', type=int, default=20000); p.add_argument('--retries', type=int, default=3)
    a = p.parse_args()
    plan = json.loads(a.plan.read_text())
    S = plan['steps']
    root = a.root.resolve()
    logs = root/'logs'; logs.mkdir(parents=True, exist_ok=True); (root/'packs').mkdir(exist_ok=True)
    mine = [pk for pk in plan['packs'] if pk['machine'] == a.machine]
    need = a.need_gib if a.need_gib is not None else plan['need_gib'][a.machine]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', CUBLAS_WORKSPACE_CONFIG=':4096:8', OMP_NUM_THREADS='2',
               PYTHONDONTWRITEBYTECODE='1')
    status_path = logs/f'launcher_{a.machine}.json'
    retries_path = logs/f'retries_{a.machine}.json'
    attempts = json.loads(retries_path.read_text()) if retries_path.is_file() else {}
    attempts.setdefault('train', {}); attempts.setdefault('post', {})
    (logs/f'done_{a.machine}.json').unlink(missing_ok=True)
    state = dict(machine=a.machine, steps=S, packs_total=len(mine), cells_total=sum(len(pk['jobs']) for pk in mine),
                 started=time.time(), packs=[], current=None, post=None, finished=None, failed_cells=[],
                 exhausted=[], nonfinite_cells=[], crashes=0)

    def write_state():
        tmp = Path(str(status_path)+'.tmp'); tmp.write_text(json.dumps(state, indent=1)); tmp.replace(status_path)

    def save_attempts():
        tmp = Path(str(retries_path)+'.tmp'); tmp.write_text(json.dumps(attempts, indent=1)); tmp.replace(retries_path)

    def log_crash(**row):
        state['crashes'] += 1
        with (logs/f'crashes_{a.machine}.jsonl').open('a') as f:
            f.write(json.dumps(dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), **row))+'\n')
        print(json.dumps(dict(crash=row)), flush=True)

    def exhaust(name, kind, cells):
        rec = dict(pack=name, kind=kind, cells=cells, time=time.time())
        if not any(e['pack'] == name and e['kind'] == kind for e in state['exhausted']):
            state['exhausted'].append(rec)
            print(json.dumps(dict(exhausted=rec)), flush=True)
        write_state()

    def absolute(job):
        j = dict(job)
        j['output'] = str(root/'runs'/job['rel']); j['train_dir'] = str(root/'training'/job['rel'])
        return j

    post = None                                                   # (procs, files, name, jobs, t0)

    def reap(block=False):
        nonlocal post
        if post is None:
            return
        procs, files, name, jobs, t0 = post
        while block and any(pr.poll() is None for pr in procs):
            time.sleep(10)
        if all(pr.poll() is not None for pr in procs):
            for f in files:
                f.close()
            bad = [j['output'] for j in jobs if not done(Path(j['output']))]
            if bad:
                log_crash(pack=name, phase=2, failed_cells=len(bad), returncodes=[pr.returncode for pr in procs])
            state['packs'].append(dict(name=name, phase=2, cells=len(jobs), failed=len(bad),
                                       minutes=round((time.time()-t0)/60, 2)))
            state['post'] = None
            print(json.dumps(dict(pack=name, phase2_done=len(jobs)-len(bad), failed=len(bad),
                                  minutes=round((time.time()-t0)/60, 1))), flush=True)
            post = None
            write_state()

    def start_post(name, jobs):
        nonlocal post
        reap(block=True)
        jobs = [j for j in jobs if staged(j) and not done(Path(j['output']))]   # the previous phase 2 may have
        if not jobs:                                                            # finished some of them meanwhile
            return
        for j in jobs:                                           # an incomplete output from a crashed phase 2
            if Path(j['output']).exists() and not done(Path(j['output'])):
                shutil.rmtree(j['output'])
        n = min(a.post_workers, len(jobs))
        procs, files = [], []
        for i in range(n):
            part = jobs[i::n]
            spec = root/'packs'/f'{name}.post{i}.json'; spec.write_text(json.dumps(part, indent=1))
            f = (logs/f'{name}.post{i}.log').open('a')
            cmd = [a.python, '-B', str(HERE/'run_pack.py'), '--phase', 'post', '--code-root', str(a.code_root),
                   '--jobs', str(spec), '--canonical-root', str(a.data),
                   '--steps', str(S), '--ckpt-every', str(a.ckpt_every), '--machine', a.machine]
            procs.append(subprocess.Popen(cmd, cwd=a.code_root, env=env, stdout=f, stderr=subprocess.STDOUT))
            files.append(f)
        post = (procs, files, name, jobs, time.time())
        state['post'] = dict(name=name, cells=len(jobs), started=time.time())
        write_state()

    def phase1(name, train):
        for j in train:
            for d in (Path(j['output']), Path(j['output']+'.pack_stage')):
                if d.exists():
                    shutil.rmtree(d)
            Path(j['output']).parent.mkdir(parents=True, exist_ok=True)
        spec = root/'packs'/f'{name}.json'; spec.write_text(json.dumps(train, indent=1))
        while True:                                              # GPU memory guard (shared GPU)
            reap()
            try:
                free = free_gib()
            except Exception as error:                           # noqa: BLE001
                free = -1.0; print(json.dumps(dict(nvidia_smi_error=repr(error))), flush=True)
            if free >= need:
                break
            state['current'] = dict(name=name, waiting_for_gpu_memory=True, free_gib=free, need_gib=need)
            write_state()
            print(json.dumps(dict(pack=name, waiting_free_gib=free, need_gib=need)), flush=True)
            time.sleep(60)
        t0 = time.time()
        state['current'] = dict(name=name, cells=len(train), started=t0, free_gib_at_start=free,
                                attempt=attempts['train'][name], status_file=str(logs/f'{name}.status.json'))
        write_state()
        print(json.dumps(dict(started_pack=name, cells=len(train), attempt=attempts['train'][name],
                              free_gib=round(free, 1))), flush=True)
        with (logs/f'{name}.log').open('a') as f:
            f.write(f"\n===== attempt {attempts['train'][name]} {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n"); f.flush()
            cmd = [a.python, '-B', str(HERE/'run_pack.py'), '--code-root', str(a.code_root), '--jobs', str(spec),
                   '--canonical-root', str(a.data), '--steps', str(S), '--ckpt-every', str(a.ckpt_every),
                   '--post-workers', '0', '--machine', a.machine, '--ref', str(HERE/'ref/trace_reference.npz'),
                   '--status', str(logs/f'{name}.status.json')]
            proc = subprocess.Popen(cmd, cwd=a.code_root, env=env, stdout=f, stderr=subprocess.STDOUT)
            while proc.poll() is None:
                reap()
                write_state()
                time.sleep(30)
        ok = [j for j in train if staged(j)]
        rec = dict(name=name, phase=1, attempt=attempts['train'][name], cells=len(train), staged=len(ok),
                   returncode=proc.returncode, train_minutes=round((time.time()-t0)/60, 2))
        state['packs'].append(rec)
        state['current'] = None
        print(json.dumps(dict(trained_pack=name, **rec)), flush=True)
        if len(ok) < len(train) or proc.returncode != 0:
            log_crash(pack=name, phase=1, attempt=attempts['train'][name], returncode=proc.returncode,
                      unstaged=len(train)-len(ok), log=str(logs/f'{name}.log'))
        return ok

    def process_pack(pk):
        """One pass over a pack: retrain unstaged cells (immediate retries), then phase 2 for staged cells."""
        name = f"{a.machine}_pack{pk['index']:03d}"
        jobs = [absolute(j) for j in pk['jobs']]
        while True:
            todo = [j for j in jobs if not done(Path(j['output']))]
            bad_nf = [j for j in todo if not staged(j) and nonfinite(j)]
            for j in bad_nf:
                if j['output'] not in state['nonfinite_cells']:
                    state['nonfinite_cells'].append(j['output'])
            post_only = [j for j in todo if staged(j)]
            train = [j for j in todo if not staged(j) and not nonfinite(j)]
            if not train:
                if post_only:
                    k = attempts['post'].get(name, 0)
                    if k >= a.retries:
                        exhaust(name, 'phase2', len(post_only))
                    else:
                        attempts['post'][name] = k+1; save_attempts()
                        start_post(name+('r' if k else ''), post_only)
                return
            if attempts['train'].get(name, 0) >= a.retries:
                exhaust(name, 'phase1', len(train))
                if post_only:
                    start_post(name+'r', post_only)
                return
            attempts['train'][name] = attempts['train'].get(name, 0)+1; save_attempts()
            ok = phase1(name, train)
            if ok or post_only:
                k = attempts['post'].get(name, 0)
                attempts['post'][name] = k+1; save_attempts()
                start_post(name+('r' if k else ''), ok+post_only)
            if len(ok) == len(train):
                return

    for pk in mine:                                              # first pass
        process_pack(pk)
    reap(block=True)
    for rnd in range(a.retries):                                 # cleanup rounds (phase-2 failures, leftovers)
        left = [pk for pk in mine if any(not done(root/'runs'/j['rel']) for j in pk['jobs'])]
        if not left:
            break
        print(json.dumps(dict(cleanup_round=rnd+1, packs=[pk['index'] for pk in left])), flush=True)
        for pk in left:
            process_pack(pk)
        reap(block=True)
    total = sum(len(pk['jobs']) for pk in mine)
    complete = sum(done(root/'runs'/j['rel']) for pk in mine for j in pk['jobs'])
    state['failed_cells'] = [str(root/'runs'/j['rel']) for pk in mine for j in pk['jobs'] if not done(root/'runs'/j['rel'])]
    state.update(finished=time.time(), complete=complete, cells_total=total)
    write_state()
    (logs/f'done_{a.machine}.json').write_text(json.dumps(dict(machine=a.machine, complete=complete, total=total,
                                                                failed=state['failed_cells'], time=time.time())))
    print(json.dumps(dict(machine=a.machine, complete=complete, total=total,
                          hours=round((time.time()-state['started'])/3600, 2))), flush=True)


if __name__ == '__main__':
    main()
