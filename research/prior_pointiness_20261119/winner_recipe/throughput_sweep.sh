#!/bin/bash
# Alone-on-GPU throughput of packed_train.py for K x batch (each config in a fresh process), plus the unchanged
# single-model train.py at the same batches as the reference. Records: winner_recipe/throughput.jsonl
# (packed, label sweep*) and winner_recipe/check/results/throughput.jsonl (train.py).
cd /home/coder/project/lid-repo
export PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=0
W=paper/notes/prior_pointiness_20261119/winner_recipe
PY=".venv/bin/python -B"
for B in 1024 4096 16384; do
  $PY $W/ref_train.py --name single_b$B --arch canonical --compile --tf32 --batch $B --measure 3000 \
      | tail -1 || echo "train.py b$B failed"
done
for B in 4096 1024 16384; do
  for K in 1 2 4 8 16 32; do
    N=$(( 30000000 / (K*B) )); (( N < 200 )) && N=200; (( N > 10000 )) && N=10000
    $PY $W/packed_train.py --tasks spiral --seeds 0-$((K-1)) --batch $B --measure $N --label sweep \
        2>&1 | tail -1 || echo "K=$K B=$B failed"
  done
done
for cfg in "8 4096" "32 1024" "32 4096"; do
  set -- $cfg
  $PY $W/packed_train.py --tasks spiral --seeds 0-$(($1-1)) --batch $2 --measure 1000 --no-compile --label sweep_nocompile \
      2>&1 | tail -1 || echo "nocompile K=$1 B=$2 failed"
done
