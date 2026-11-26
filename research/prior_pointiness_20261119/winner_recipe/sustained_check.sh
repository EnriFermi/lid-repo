#!/bin/bash
# (1) overhead of two peak-LR groups (K = 6, b4096, short), (2) sustained (~150 s) throughput of the best packings,
# with GPU clocks / power / throttle reasons sampled every 5 s into check/sustained_clocks.csv.
cd /home/coder/project/lid-repo
export PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=0
W=paper/notes/prior_pointiness_20261119/winner_recipe
PY=".venv/bin/python -B"
nvidia-smi --query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,utilization.gpu,clocks_throttle_reasons.active \
    --format=csv -l 5 > $W/check/sustained_clocks.csv &
SMI=$!
$PY $W/packed_train.py --seeds 0 1 2 0 1 2 --batch 4096 --measure 2000 --label k6_one_lr 2>&1 | tail -1
$PY $W/packed_train.py --seeds 0 1 2 0 1 2 --lrs 3e-4 3e-4 3e-4 1e-3 1e-3 1e-3 --batch 4096 --measure 2000 --label k6_two_lr 2>&1 | tail -1
$PY $W/packed_train.py --seeds 0-31 --batch 4096 --measure 5400 --label sustained 2>&1 | tail -1
$PY $W/packed_train.py --seeds 0-15 --batch 16384 --measure 3000 --label sustained 2>&1 | tail -1
kill $SMI
