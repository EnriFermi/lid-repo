"""Write a pack spec: python make_spec.py NAME STEPS BATCH 'variant:key=val,key=val;variant2:...' [--seeds 0] [--tasks all]
   [--arch width=1024,blocks=4] [--precision tf32] [--beta 2 --nu inf]
Each variant gets one member per (task, seed)."""
import argparse
import json
from pathlib import Path

import common as C


def conv(v):
    try:
        return int(v) if v.isdigit() else float(v)
    except ValueError:
        return v


def main():
    p = argparse.ArgumentParser()
    p.add_argument('name'); p.add_argument('steps', type=int); p.add_argument('batch', type=int)
    p.add_argument('variants'); p.add_argument('--seeds', default='0'); p.add_argument('--tasks', default='all')
    p.add_argument('--arch', default=''); p.add_argument('--precision', default='tf32')
    p.add_argument('--beta', default='2'); p.add_argument('--nu', default='inf')
    a = p.parse_args()
    tasks = [s for _, _, s in C.TASKS] if a.tasks == 'all' else a.tasks.split(',')
    seeds = [int(s) for s in a.seeds.split(',')]
    members = []
    for vs in a.variants.split(';'):
        name, _, kv = vs.partition(':')
        opts = {k: conv(v) for k, v in (x.split('=') for x in kv.split(',') if x)}
        for s in seeds:
            for t in tasks:
                members.append(dict(variant=name, task=t, seed=s, **opts))
    spec = dict(name=a.name, steps=a.steps, batch=a.batch, precision=a.precision, beta=a.beta, nu=a.nu, members=members)
    if a.arch:
        spec['arch'] = {k: conv(v) for k, v in (x.split('=') for x in a.arch.split(','))}
    (C.HERE/'specs').mkdir(exist_ok=True)
    (C.HERE/'specs'/f'{a.name}.json').write_text(json.dumps(spec, indent=1))
    print(C.HERE/'specs'/f'{a.name}.json', len(members), 'members')


if __name__ == '__main__':
    main()
