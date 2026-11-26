"""K generalized-t two-head cells trained as one winner-recipe pack (winner_pack.py), each finished by fair_campaign.run.

Adapted copy of gent_grid/run_pack.py (that file and the frozen worktree stay untouched).

Every job is the canonical rectified_flow cell of experiments.fair_campaign.run (data, fit/holdout partition seed 0,
point core, 29-point lambda grid, supervised selection on the holdout, test metrics, verify_measurements) with the
generalized-t source (native_variant gent_flowmatching, two cores; the ball has Response only, exactly as
gent_grid/run_cell.py) and the training replaced by the winner recipe:
  actual_config: seed = job seed, steps = S, batch 4096, lr 3e-4, wd 1e-6, clip 1.0, warmup_steps = int(0.02 S),
    terminal_decay_steps = S - warmup (cosine to 0.01 of peak), ema_decay 0.9998, ema_start_step = int(0.75 S),
    validation_interval_steps = S (one validation, at the end, on the EMA weights), deterministic = False,
    optimizer_schedule_policy = native_v1 (TrainingConfig forbids warmup under shared_terminal_v1),
    training_execution = vmap_pack_v1 (TrainingConfig accepts only single_v1 / vmap_pack_v1);
  resolved.training_execution = winner_pack_v1, resolved.pack = {execution, machine, size, position, members,
    recipe (winner_pack.recipe(S)), trainer_sha256, train_dir, training_minutes, stage_fingerprint_sha256}.
The model weights used for selection and test are the EMA weights at the last step (no checkpoint selection).

Phase 1 (--phase pack): every job runs run() in its own thread with output <output>.pack_stage; the training calls of
all threads join one winner_pack.train_pack() call; the threads stop after training, leaving model.pt, history and
pack_stage.json = fingerprint (sha256 of fit and holdout arrays, resolved config, source hashes, recipe, trainer sha).
Phase 2 (--phase post, one process per worker): run() again into the real output; the staged checkpoint is used only
if the data, config, source hashes, recipe and trainer sha equal the fingerprint; selection, test inference and
verify_measurements are canonical. The stage is removed after completion; the training directory (checkpoints every
20k steps, trace log, per-step losses) stays.
With --post-workers 0 phase 1 exits after staging (the launcher runs phase 2 in the background).

  python -B run_pack.py --code-root <code> --jobs jobs.json --canonical-root <data> --steps S --ref ref/trace_reference.npz
jobs.json: [{"cell": "e1/e1_spiral_pca/coefficients", "seed": 0, "beta": "2", "nu": "inf", "output": "<dir>",
             "train_dir": "<dir>"}, ...]
"""
import argparse
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import traceback

import numpy as np

HERE = Path(__file__).resolve().parent
STAGE_SUFFIX = '.pack_stage'


def job_id(job):
    return f"{job['cell']}|seed{job['seed']}|b{job['beta']}_n{job['nu']}"


def array_sha(value):
    value = np.ascontiguousarray(np.asarray(value))
    return hashlib.sha256(str((value.dtype.str, value.shape)).encode()+value.tobytes()).hexdigest()


def stage_dir(job):
    return Path(job['output']+STAGE_SUFFIX)


class Staged(Exception):
    """Phase 1 ends a job's run() right after its pack training."""


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--code-root', type=Path, required=True); p.add_argument('--jobs', type=Path, required=True)
    p.add_argument('--canonical-root', type=Path, required=True); p.add_argument('--device', default='cuda')
    p.add_argument('--steps', type=int, required=True, help='S, the per-model step budget of the recipe')
    p.add_argument('--ckpt-every', type=int, default=20000)
    p.add_argument('--ref', type=Path, default=HERE/'ref/trace_reference.npz')
    p.add_argument('--machine', default=os.uname().nodename)
    p.add_argument('--post-workers', type=int, default=6, help='phase-2 processes (0: stage only)')
    p.add_argument('--phase', choices=['pack', 'post'], default='pack')
    p.add_argument('--members', type=Path, help='phase 1: the pack job list (default --jobs); phase 2 takes the '
                   'pack members from each stage')
    p.add_argument('--measure', type=int, default=0, help='phase 1 throughput only: N timed steps, nothing staged')
    p.add_argument('--status', type=Path, help='phase 1: JSON progress file')
    a = p.parse_args()
    root = a.code_root.resolve()
    sys.path.insert(0, str(root))
    sys.path.insert(1, str(HERE))
    from experiments import fair_campaign, fair_outputs
    from experiments.fair_protocol import ROOT, source_identity, COMMON_TRAINING_KEYS
    from models import training
    from models.native_gent import kernel_parameters, is_ball as gent_is_ball
    import winner_pack as W
    if ROOT.resolve() != root:
        raise RuntimeError(f'imported the campaign from {ROOT}, expected {root}')
    jobs = json.loads(a.jobs.read_text())
    members = json.loads(a.members.read_text()) if a.members else jobs
    ids = [job_id(j) for j in members]
    if len(set(ids)) != len(ids):
        raise ValueError('duplicate jobs in one pack')
    recipe = W.recipe(a.steps, a.ckpt_every)
    trainer_sha = W.trainer_sha256()
    context = threading.local()

    def is_ball(job):
        return gent_is_ball(*kernel_parameters(argparse.Namespace(gent_beta=job['beta'], gent_nu=job['nu'])))

    resolve = fair_campaign.resolve

    def pack_resolve(variant, *args, **kwargs):
        job = context.job
        if variant != 'rectified_flow':
            raise ValueError('packs replace the rectified_flow cell only')
        if kwargs.get('steps') is not None or kwargs.get('preflight'):
            raise ValueError('the recipe budget comes from --steps; run() must not pass steps/preflight')
        config, resolved = resolve(variant, *args, **kwargs)
        if (config.time_min, config.time_max) != (W.TIME_MIN, W.TIME_MAX):
            raise ValueError('rectified_flow time range differs from the recipe')
        config = dataclasses.replace(config, seed=job['seed'], native_variant='gent_flowmatching',
                                     gent_beta=job['beta'], gent_nu=job['nu'], **W.config_fields(a.steps))
        stage = getattr(context, 'stage', None)
        mem = stage['members'] if stage is not None else ids         # the training pack (phase 1 records it)
        pack = dict(execution=W.EXECUTION, machine=stage['machine'] if stage is not None else a.machine,
                    size=len(mem), position=mem.index(job_id(job)), members=mem, recipe=recipe,
                    trainer_sha256=trainer_sha, train_dir=job['train_dir'],
                    noise='own CUDA generator per model, seeded with the job seed')
        if stage is not None:
            pack.update(training_minutes=stage['training_minutes'], stage_fingerprint_sha256=stage['sha256'])
        resolved = dict(resolved, seed_override=job['seed'], training_execution=W.EXECUTION, pack=pack,
                        gent=dict(beta=job['beta'], nu=job['nu'], base_variant='rectified_flow', cores=2,
                                  readouts=['response'] if is_ball(job) else ['full', 'response'],
                                  score_core_trained=not is_ball(job)),
                        actual_parameters=2*resolved['reference_parameters'],
                        common_training={k: getattr(config, k) for k in COMMON_TRAINING_KEYS})
        return config, resolved

    readouts = fair_outputs.readouts

    def pack_readouts(variant):
        job = getattr(context, 'job', None)
        if variant == 'rectified_flow' and job is not None and is_ball(job):
            return ('response',)
        return readouts(variant)

    # Hydra keeps global state: compose the campaign config once, under a lock, for all threads.
    inventory, inventory_lock, inventory_cache = fair_campaign.inventory, threading.Lock(), []

    def locked_inventory():
        with inventory_lock:
            if not inventory_cache:
                inventory_cache.append(inventory())
            return inventory_cache[0]

    fair_campaign.inventory = locked_inventory
    fair_campaign.resolve = pack_resolve
    fair_outputs.readouts = pack_readouts

    def run_job(job, output):
        fair_campaign.run(argparse.Namespace(variant='rectified_flow', cell=job['cell'], output=output,
            canonical_root=a.canonical_root, generated_root=None, device=a.device, steps=None,
            preflight=False, reference=None))

    if a.phase == 'post':
        def pretrained(family, fit, holdout, config, checkpoint_path, log_callback=None, *, progress_checkpoint_path=None):
            stage = context.stage
            if (array_sha(fit), array_sha(holdout)) != (stage['fit_sha256'], stage['holdout_sha256']):
                raise ValueError('fit/holdout data differ from the pack training')
            if json.dumps(config.to_dict(), sort_keys=True) != json.dumps(stage['config'], sort_keys=True):
                raise ValueError('resolved config differs from the pack training')
            if source_identity() != stage['source_sha256']:
                raise ValueError('source changed between pack training and evaluation')
            if json.dumps(recipe, sort_keys=True) != json.dumps(stage['recipe'], sort_keys=True):
                raise ValueError('training recipe differs from the pack training')
            if trainer_sha != stage['trainer_sha256']:
                raise ValueError('winner_pack.py changed between pack training and evaluation')
            shutil.copyfile(context.stage_path/'model.pt', checkpoint_path)
            if log_callback is not None:
                for line in (context.stage_path/'history.jsonl').read_text().splitlines():
                    row = json.loads(line); row.pop('elapsed_seconds', None); log_callback(row)
            return training.load_checkpoint(checkpoint_path, device=config.device)

        training.train_model = pretrained
        failed = 0
        for job in jobs:
            context.job, context.stage_path = job, stage_dir(job)
            t0 = time.time()
            try:
                text = (context.stage_path/'pack_stage.json').read_text()
                context.stage = dict(json.loads(text), sha256=hashlib.sha256(text.encode()).hexdigest())
                run_job(job, Path(job['output']))
                shutil.rmtree(context.stage_path)
                print(json.dumps(dict(job=job_id(job), status='complete', seconds=round(time.time()-t0, 1))), flush=True)
            except BaseException as error:
                failed += 1
                print(json.dumps(dict(job=job_id(job), status='failed', error=repr(error))), flush=True)
                traceback.print_exc()
        sys.exit(1 if failed else 0)

    # ---------------- phase 1: pack training ----------------
    ref = np.load(a.ref, allow_pickle=False) if a.ref else None
    lock = threading.Condition()
    requests, failures, done = {}, {}, set()
    trained = threading.Event()

    def pack_train(family, fit, holdout, config, checkpoint_path, log_callback=None, *, progress_checkpoint_path=None):
        k, job = context.k, context.job
        context.fingerprint = dict(fit_sha256=array_sha(fit), holdout_sha256=array_sha(holdout), config=config.to_dict())
        trace = None
        if ref is not None:
            tag = job['cell'].replace('/', '__')
            gaussian = (job['beta'], job['nu']) == ('2', 'inf')
            trace = dict(x=ref[f'{tag}__x'], lam=ref[f'{tag}__lam'], ref=ref[f'{tag}__Tref'] if gaussian else None)
        with lock:
            requests[k] = W.Member(family, fit, holdout, config, Path(checkpoint_path), log_callback, name=job_id(job),
                                   cell=job['cell'], train_dir=Path(job['train_dir']), trace=trace)
            lock.notify_all()
        trained.wait()
        if 'pack' in failures:
            raise RuntimeError('pack training failed') from failures['pack']
        if k in failures:
            raise RuntimeError('model failed in the pack') from failures[k]
        raise Staged()

    training.train_model = pack_train

    def worker(k, job):
        context.job, context.k = job, k
        stage = stage_dir(job)
        try:
            if stage.exists():
                shutil.rmtree(stage)                     # a stale stage of this very job from a crashed pack
            run_job(job, stage)
            raise RuntimeError('run() returned without training')
        except Staged:
            manifest = json.loads((stage/'manifest.json').read_text())
            (stage/'pack_stage.json').write_text(json.dumps(dict(
                context.fingerprint, source_sha256=manifest['source_sha256'], recipe=recipe,
                trainer_sha256=trainer_sha, machine=a.machine, members=ids,
                training_minutes=round(training_minutes[0], 2)), indent=1))
        except BaseException as error:
            failures.setdefault(k, error)
            print(json.dumps(dict(job=ids[k], status='failed_in_pack', error=repr(error))), flush=True)
            if not isinstance(error, RuntimeError) or 'pack' not in str(error):
                traceback.print_exc()
        finally:
            with lock:
                done.add(k)
                lock.notify_all()

    training_minutes = [0.]
    threads = [threading.Thread(target=worker, args=(k, j), daemon=True) for k, j in enumerate(jobs)]
    for t in threads:
        t.start()
    with lock:                                           # every job has either asked to train or failed
        lock.wait_for(lambda: all(k in requests or k in done for k in range(len(jobs))))
    order = sorted(requests)
    start = time.time()
    print(json.dumps(dict(status='training', size=len(order), failed_before=len(jobs)-len(order), steps=a.steps)),
          flush=True)

    def status(row):
        if a.status:
            tmp = Path(str(a.status)+'.tmp'); tmp.write_text(json.dumps(dict(row, jobs=str(a.jobs), size=len(order))))
            tmp.replace(a.status)

    try:
        if order and a.measure:
            for k in order:
                for d in (Path(requests[k].train_dir),):
                    d.mkdir(parents=True, exist_ok=True)
            res = W.train_pack([requests[k] for k in order], measure=a.measure)
            print(json.dumps(dict(status='measured', **res)), flush=True)
            os._exit(0)
        if order:
            for k in order:
                d = Path(requests[k].train_dir)
                if d.exists():
                    shutil.rmtree(d)                     # a stale training dir of this job from a crashed pack
            out = W.train_pack([requests[k] for k in order], ckpt_every=a.ckpt_every,
                               status=status, print_fn=lambda s: print(s, flush=True))
            for k, r in zip(order, out['results']):
                if r is None:
                    failures[k] = FloatingPointError('non-finite training (see train.json)')
            print(json.dumps(dict(status='pack_trained', **{k: v for k, v in out.items() if k != 'results'})), flush=True)
    except BaseException as error:
        failures['pack'] = error
        traceback.print_exc()
    training_minutes[0] = (time.time()-start)/60
    import gc, torch
    gc.collect(); torch.cuda.empty_cache()              # phase 2 runs in other processes
    print(json.dumps(dict(status='trained', minutes=round(training_minutes[0], 2))), flush=True)
    trained.set()
    for t in threads:
        t.join()
    staged = [j for k, j in enumerate(jobs) if k not in failures and 'pack' not in failures]
    print(json.dumps(dict(status='staged', staged=len(staged), failed=len(jobs)-len(staged))), flush=True)
    if a.post_workers == 0:
        sys.exit(0 if len(staged) == len(jobs) else 1)

    # ---------------- phase 2: canonical selection/test in parallel processes ----------------
    split = [staged[i::a.post_workers] for i in range(a.post_workers) if staged[i::a.post_workers]]
    procs = []
    for i, part in enumerate(split):
        spec = Path(str(a.jobs)+f'.post{i}.json'); spec.write_text(json.dumps(part, indent=1))
        cmd = [sys.executable, '-B', os.path.abspath(__file__), '--phase', 'post', '--code-root', str(root),
               '--jobs', str(spec), '--members', str(a.jobs), '--canonical-root', str(a.canonical_root),
               '--device', a.device, '--steps', str(a.steps), '--ckpt-every', str(a.ckpt_every),
               '--machine', a.machine]
        procs.append(subprocess.Popen(cmd, cwd=root))
    post_failed = sum(proc.wait() != 0 for proc in procs)
    bad = len(jobs)-sum((Path(j['output'])/'complete.json').is_file() for j in jobs)
    print(json.dumps(dict(status='pack_done', complete=len(jobs)-bad, failed=bad, post_processes_failed=post_failed,
                          minutes=round((time.time()-start)/60, 2))), flush=True)
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
