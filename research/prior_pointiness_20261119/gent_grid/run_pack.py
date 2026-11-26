"""Several benchmark cells trained as one pack (models.packed_training), each finished by fair_campaign.run.

Every job is the canonical rectified_flow cell of experiments.fair_campaign.run (data, fit/holdout
partition seed 0, point core, 128k steps, AdamW, clip 1.0 per model, EMA, lowest-holdout-loss checkpoint,
29-point lambda grid, supervised and Kneedle selection, test metrics, verify_measurements).

Phase 1 (this process): every job runs run() in its own thread with output <output>.pack_stage; the
training call of every thread joins one shared train_packed() call. The thread then stops, leaving the
checkpoint, history and a fingerprint (sha256 of the fit and holdout arrays, config, source hashes).
Phase 2 (--post-workers processes): every job runs run() again with its real output directory; there
train_model returns the staged checkpoint after checking that the data, config and source hashes equal
the fingerprint. Selection, test inference and verify_measurements are canonical and run in parallel
processes (threads would serialise on the GIL). The staging directory is removed after completion.

Per job the resolved config changes in:
  * training seed (initialisation, batch order) = job seed; corruption noise from the pack generator;
  * training_execution = vmap_pack_v1; resolved.pack = {execution, pack_seed, size, position, members,
    training_minutes};
  * optional generalized-t source (native_variant gent_flowmatching, gent_beta, gent_nu; two cores; the
    ball has Response only), exactly as gent_grid/run_cell.py.

  /home/coder/project/lid-repo/.venv/bin/python run_pack.py --code-root <worktree> --jobs jobs.json \
      --canonical-root /home/coder/project/lid-repo/data/lid_benchmarks_exact/benchmarks
jobs.json: [{"cell": "e1/e1_spiral_pca/coefficients", "seed": 0, "beta": "4", "nu": "5", "output": "<dir>"},
            {"cell": ..., "seed": 1, "variant": "rectified_flow", "output": ...}, ...]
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

STAGE_SUFFIX = '.pack_stage'


def job_id(job):
    return f"{job['cell']}|seed{job['seed']}|" + (f"b{job['beta']}_n{job['nu']}" if 'beta' in job else job['variant'])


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
    p.add_argument('--steps', type=int); p.add_argument('--preflight', action='store_true')
    p.add_argument('--pack-seed', type=int, help='default: derived from the sorted job ids')
    p.add_argument('--post-workers', type=int, default=8, help='phase-2 processes')
    p.add_argument('--phase', choices=['pack', 'post'], default='pack')
    p.add_argument('--members', type=Path, help='phase 2: the whole pack job list (for positions)')
    a = p.parse_args()
    root = a.code_root.resolve()
    sys.path.insert(0, str(root))
    from experiments import fair_campaign, fair_outputs
    from experiments.fair_protocol import ROOT, source_identity
    from models import training
    if ROOT.resolve() != root:
        raise RuntimeError(f'imported the campaign from {ROOT}, expected {root}')
    jobs = json.loads(a.jobs.read_text())
    members = json.loads(a.members.read_text()) if a.members else jobs
    ids = [job_id(j) for j in members]
    if len(set(ids)) != len(ids):
        raise ValueError('duplicate jobs in one pack')
    pack_seed = a.pack_seed if a.pack_seed is not None else \
        int(hashlib.sha256('\n'.join(sorted(ids)).encode()).hexdigest()[:8], 16) % 2**31
    context = threading.local()

    def is_ball(job):
        return job.get('beta') == 'inf'

    resolve = fair_campaign.resolve

    def pack_resolve(variant, *args, **kwargs):
        job = context.job
        if variant != 'rectified_flow':
            raise ValueError('packs replace the rectified_flow cell only')
        config, resolved = resolve(variant, *args, **kwargs)
        extra = dict(seed=job['seed'], training_execution='vmap_pack_v1')
        pack = dict(execution='vmap_pack_v1', pack_seed=pack_seed, size=len(members), position=ids.index(job_id(job)),
                    members=ids, noise='one generator for the pack, seeded pack_seed')
        if getattr(context, 'stage', None) is not None:
            pack.update(training_minutes=context.stage['training_minutes'],
                        stage_fingerprint_sha256=context.stage['sha256'])
        resolved = dict(resolved, seed_override=job['seed'], pack=pack)
        if 'beta' in job:
            extra.update(native_variant='gent_flowmatching', gent_beta=job['beta'], gent_nu=job['nu'])
            resolved.update(gent=dict(beta=job['beta'], nu=job['nu'], base_variant='rectified_flow', cores=2,
                                      readouts=['response'] if is_ball(job) else ['full', 'response']),
                            actual_parameters=2*resolved['reference_parameters'])
        elif job.get('variant') != 'rectified_flow':
            raise ValueError('a job is either generalized-t (beta, nu) or plain rectified_flow')
        if isinstance(resolved.get('common_training'), dict):
            resolved['common_training'] = dict(resolved['common_training'], seed=job['seed'])
        return dataclasses.replace(config, **extra), resolved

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
            canonical_root=a.canonical_root, generated_root=None, device=a.device, steps=a.steps,
            preflight=a.preflight, reference=None))

    if a.phase == 'post':
        def pretrained(family, fit, holdout, config, checkpoint_path, log_callback=None, *, progress_checkpoint_path=None):
            stage = context.stage
            if (array_sha(fit), array_sha(holdout)) != (stage['fit_sha256'], stage['holdout_sha256']):
                raise ValueError('fit/holdout data differ from the pack training')
            if json.dumps(config.to_dict(), sort_keys=True) != json.dumps(stage['config'], sort_keys=True):
                raise ValueError('resolved config differs from the pack training')
            if source_identity() != stage['source_sha256']:
                raise ValueError('source changed between pack training and evaluation')
            shutil.copyfile(context.stage_path/'model.pt', checkpoint_path)
            if log_callback is not None:
                for line in (context.stage_path/'history.jsonl').read_text().splitlines():
                    row = json.loads(line); row.pop('elapsed_seconds', None); log_callback(row)
            return training.load_checkpoint(checkpoint_path, device=config.device)

        training.train_model = pretrained
        failed = 0
        for job in jobs:
            context.job, context.stage_path = job, stage_dir(job)
            try:
                text = (context.stage_path/'pack_stage.json').read_text()
                context.stage = dict(json.loads(text), sha256=hashlib.sha256(text.encode()).hexdigest())
                run_job(job, Path(job['output']))
                shutil.rmtree(context.stage_path)
                print(json.dumps(dict(job=job_id(job), status='complete')), flush=True)
            except BaseException as error:
                failed += 1
                print(json.dumps(dict(job=job_id(job), status='failed', error=repr(error))), flush=True)
                traceback.print_exc()
        sys.exit(1 if failed else 0)

    # ---------------- phase 1: pack training ----------------
    from models.packed_training import PackJob, train_packed
    lock = threading.Condition()
    requests, results, failures, done = {}, {}, {}, set()
    trained = threading.Event()

    def pack_train(family, fit, holdout, config, checkpoint_path, log_callback=None, *, progress_checkpoint_path=None):
        k = context.k
        context.fingerprint = dict(fit_sha256=array_sha(fit), holdout_sha256=array_sha(holdout), config=config.to_dict())
        with lock:
            requests[k] = PackJob(family, fit, holdout, config, Path(checkpoint_path), log_callback)
            lock.notify_all()
        trained.wait()
        if 'pack' in failures:
            raise RuntimeError('pack training failed') from failures['pack']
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
                context.fingerprint, source_sha256=manifest['source_sha256'], pack_seed=pack_seed,
                training_minutes=round(training_minutes[0], 2)), indent=1))
        except BaseException as error:
            failures[k] = error
            print(json.dumps(dict(job=ids[k], status='failed_in_pack', error=repr(error))), flush=True)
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
    print(json.dumps(dict(status='training', pack_seed=pack_seed, size=len(order), failed_before=len(jobs)-len(order))),
          flush=True)
    try:
        if order:
            train_packed([requests[k] for k in order], pack_seed=pack_seed)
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

    # ---------------- phase 2: canonical selection/test in parallel processes ----------------
    workdir = Path(jobs[0]['output']).parent
    split = [staged[i::a.post_workers] for i in range(a.post_workers) if staged[i::a.post_workers]]
    procs = []
    for i, part in enumerate(split):
        spec = Path(str(a.jobs)+f'.post{i}.json'); spec.write_text(json.dumps(part, indent=1))
        cmd = [sys.executable, os.path.abspath(__file__), '--phase', 'post', '--code-root', str(root),
               '--jobs', str(spec), '--members', str(a.jobs), '--canonical-root', str(a.canonical_root),
               '--device', a.device, '--pack-seed', str(pack_seed)]
        cmd += (['--steps', str(a.steps)] if a.steps else []) + (['--preflight'] if a.preflight else [])
        procs.append(subprocess.Popen(cmd, cwd=root))
    post_failed = sum(proc.wait() != 0 for proc in procs)
    bad = len(jobs)-sum((Path(j['output'])/'complete.json').is_file() for j in jobs)
    print(json.dumps(dict(status='pack_done', complete=len(jobs)-bad, failed=bad, post_processes_failed=post_failed,
                          minutes=round((time.time()-start)/60, 2), workdir=str(workdir))), flush=True)
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
