"""Table of the throughput sweep (throughput_sweep.sh): packed records from winner_recipe/throughput.jsonl
(label sweep / sweep_nocompile, last record per config) and train.py records from check/results/throughput.jsonl."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def last_by(path, key, keep):
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if keep(r):
                out[key(r)] = r
    return out


single = last_by(HERE/'check'/'results'/'throughput.jsonl', lambda r: r['batch'],
                 lambda r: r['name'].startswith('single_b'))
packed = last_by(HERE/'throughput.jsonl', lambda r: (r['label'], r['K'], r['batch']),
                 lambda r: r['label'] in ('sweep', 'sweep_nocompile'))
base = single.get(4096, {}).get('steps_per_s', 0)*4096
print('single-model train.py (unchanged), alone:')
for b, r in sorted(single.items()):
    print(f"  batch {b:6d}: {r['steps_per_s']:8.1f} steps/s = {r['steps_per_s']*b/1e6:6.2f} M samples/s")
print('\n| compile | batch | K | steps/s (each model) | aggregate M samples/s | x vs train.py b4096 | peak alloc GiB | '
      'device used GiB | warm-up+capture s |')
print('|---|---|---|---|---|---|---|---|---|')
for (lab, k, b), r in sorted(packed.items(), key=lambda kv: (kv[0][0], kv[0][2], kv[0][1])):
    print(f"| {'yes' if r['compile'] else 'no'} | {b} | {k} | {r['steps_per_s']:.1f} | {r['samples_per_s']/1e6:.2f} | "
          f"{r['samples_per_s']/base if base else float('nan'):.2f} | {r['peak_allocated_gib']:.1f} | "
          f"{r['device_used_gib']:.1f} | {r['compile_seconds']:.0f} |")
best = max((r for r in packed.values() if r['compile']), key=lambda r: r['samples_per_s'], default=None)
if best:
    print(f"\nbest: K={best['K']} batch={best['batch']}: {best['samples_per_s']/1e6:.2f} M samples/s aggregate, "
          f"{best['steps_per_s']:.1f} steps/s per model, peak allocated {best['peak_allocated_gib']:.1f} GiB")
