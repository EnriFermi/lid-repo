"""Run the UNCHANGED single-model paper/notes/spiral_autoresearch_20261120/train.py, with its outputs redirected
into winner_recipe/check/ (train.py writes runs/<name>/ and results/throughput.jsonl under its own folder,
which is read-only for this study). Arguments are passed through to train.main().

  cd /home/coder/project/lid-repo && PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=0 \
    .venv/bin/python -B paper/notes/prior_pointiness_20261119/winner_recipe/ref_train.py --name ref_s0 \
    --arch canonical --compile --tf32 --batch 4096 --lr 3e-4 --schedule cosine --warmup 0.02 --final-lr-ratio 0.01 \
    --ema-decay 0.9998 --ema-start 0.75 --steps 20000 --rate 680 --log-every 2000 --seed 0
"""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, '/home/coder/project/lid-repo/paper/notes/spiral_autoresearch_20261120')
import common  # noqa: E402
import train  # noqa: E402

CHECK = HERE/'check'
(CHECK/'results').mkdir(parents=True, exist_ok=True)
common.HERE = CHECK            # train.py appends --measure records to common.HERE/'results'/'throughput.jsonl'
train.RUNS = CHECK/'ref_runs'  # train.py writes a training run to RUNS/<name>/

if __name__ == '__main__':
    train.main()
