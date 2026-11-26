#!/bin/bash
# Canonical spiral recipe, seeds 0-4, holdout loss on shared triples every 500 steps; resumes the paused
# autoresearch queue (process group 2454476) when done or on failure.
trap 'kill -CONT -- -2454476 2>/dev/null; echo "resumed autoresearch queue"' EXIT
cd /home/coder/project/lid-repo
for s in 0 1 2 3 4; do
  PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=0 .venv/bin/python -B \
    paper/notes/prior_pointiness_20261119/seed_pilot/common_val/train_common_val.py \
    --name canon_s$s --seed $s --arch canonical --steps 128000 --compile --log-every 32000 || echo "seed $s failed"
done
echo "all seeds done"
