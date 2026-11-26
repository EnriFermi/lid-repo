"""Re-run experiments.fair_campaign.verify_measurements on complete.json receipts of this grid (standalone).
The ball (beta = nu = inf) has Response only, so for it fair_outputs.readouts('rectified_flow') is patched to
('response',) exactly as run_pack.py does during the run; every other receipt is verified unpatched.
  python -B verify_receipts.py --code-root <worktree> <complete.json> ...   (or a directory to search)"""
import argparse, json, sys
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument('--code-root', type=Path, required=True); p.add_argument('paths', nargs='+', type=Path)
a = p.parse_args()
sys.path.insert(0, str(a.code_root.resolve()))
from experiments import fair_campaign, fair_outputs
base = fair_outputs.readouts
files = [f for x in a.paths for f in ([x] if x.is_file() else sorted(x.rglob('complete.json')))]
bad = 0
for f in files:
    row = json.loads(f.read_text())
    ball = row['resolved'].get('gent', {}).get('beta') == 'inf'
    fair_outputs.readouts = (lambda v: ('response',) if v == 'rectified_flow' else base(v)) if ball else base
    try:
        fair_campaign.verify_measurements(f)
        status = 'verified'
    except Exception as error:  # noqa: BLE001
        status = f'FAILED {error!r}'; bad += 1
    print(json.dumps(dict(receipt=str(f), ball_patch=ball, status=status)), flush=True)
print(json.dumps(dict(verified=len(files)-bad, failed=bad)))
sys.exit(1 if bad else 0)
