"""Throughput of candidate architectures on one H100: training samples/s (CUDA-graph step, bf16, compile,
channels_last) and readout JVP rows/s (fp32, no TF32). Appends rows to bench.jsonl.

  python -u -B bench.py --arch '{"kind":"frozen","width":32}' --batch 1024 --steps 200
"""
import argparse
import json
import time
from types import SimpleNamespace

import numpy as np
import torch

import common as C
import train as TR


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--arch', required=True); p.add_argument('--batch', type=int, nargs='+', default=[1024])
    p.add_argument('--steps', type=int, default=200); p.add_argument('--nograph', action='store_true')
    p.add_argument('--eval', action='store_true'); p.add_argument('--tag', default='')
    p.add_argument('--beta', default='2'); p.add_argument('--nu', default='inf')
    a = p.parse_args()
    data = C.datasets()
    for B in a.batch:
        args = SimpleNamespace(**{**TR.DEFAULTS, 'name': 'bench', 'out': '/home/coder/tmp/claude-1000/-home-coder-project/'
                                  'f65ba975-fb75-4d9a-924f-17ce0ff01a09/scratchpad/bench', 'arch': a.arch, 'batch': B,
                                  'steps': a.steps, 'graph': not a.nograph, 'log_every': a.steps, 'beta': a.beta, 'nu': a.nu})
        model, info, _ = TR.train(args, data=data, log=lambda *x: None)
        row = dict(tag=a.tag, arch=json.loads(a.arch), batch=B, beta=a.beta, nu=a.nu, graph=not a.nograph, params=info['params'],
                   samples_per_s=info['samples_per_s'], steps_per_s=info['steps_per_s'],
                   compile_s=info['compile_seconds'], peak_gib=info['peak_mem_gib'])
        if a.eval:
            torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
            model = model.float().to(memory_format=torch.contiguous_format).eval()
            x = data['holdout'][:256]
            C.readout(model, x[:32], 1.0, 16)
            torch.cuda.synchronize(); t0 = time.time()
            C.readout(model, x, 1.0, 16)
            torch.cuda.synchronize()
            row['jvp_rows_per_s'] = 256*16/(time.time()-t0)
        print(json.dumps(row), flush=True)
        with open(C.HERE/'bench.jsonl', 'a') as f:
            f.write(json.dumps(row)+'\n')


if __name__ == '__main__':
    main()
