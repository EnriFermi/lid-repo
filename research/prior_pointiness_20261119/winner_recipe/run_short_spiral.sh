#!/bin/bash
# Part B: spiral, winner recipe at the grid step budget (compute_budget.py, batch 4096): one pack of 6 models,
# seeds 0 1 2 at peak LR 3e-4 (the chosen LR) and seeds 0 1 2 at peak LR 1e-3 (side comparison); then Full LID curves.
set -e
cd /home/coder/project/lid-repo
export PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=0
W=paper/notes/prior_pointiness_20261119/winner_recipe
PY=".venv/bin/python -B"
S=87800
OUT=$W/runs/spiral_s${S}_b4096
$PY $W/packed_train.py --tasks spiral --seeds 0 1 2 0 1 2 --lrs 3e-4 3e-4 3e-4 1e-3 1e-3 1e-3 --batch 4096 \
    --steps $S --log-every 10000 --eval-splits holdout test --out $OUT
$PY $W/lid_eval.py --model $OUT/model_000.pt $OUT/model_001.pt $OUT/model_002.pt $OUT/model_003.pt \
    $OUT/model_004.pt $OUT/model_005.pt \
    --name spiral_${S}_lr3e-4_s0 spiral_${S}_lr3e-4_s1 spiral_${S}_lr3e-4_s2 \
    spiral_${S}_lr1e-3_s0 spiral_${S}_lr1e-3_s1 spiral_${S}_lr1e-3_s2
