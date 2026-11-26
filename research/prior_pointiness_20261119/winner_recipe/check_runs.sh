#!/bin/bash
# Correctness runs for packed_train.py (GPU 0 alone, one after another). Outputs in winner_recipe/check/.
set -e
cd /home/coder/project/lid-repo
export PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=0
W=paper/notes/prior_pointiness_20261119/winner_recipe
PY=".venv/bin/python -B"
STEPS=20000
# 1. reference: unchanged single-model train.py (canonical PointResidualCore), winner recipe, seed 0
$PY $W/ref_train.py --name ref_s0_20k --arch canonical --compile --tf32 --batch 4096 --lr 3e-4 --schedule cosine \
    --warmup 0.02 --final-lr-ratio 0.01 --ema-decay 0.9998 --ema-start 0.75 --wd 1e-6 --clip 1.0 \
    --steps $STEPS --rate 680 --log-every 2000 --seed 0
# 2. packed K = 1, seed 0
$PY $W/packed_train.py --tasks spiral --seeds 0 --steps $STEPS --log-every 2000 --eval-splits holdout test \
    --out $W/check/packed_k1_s0_20k
# 3. packed K = 4, seeds 0 1 0 2 (slots 0 and 2 identical setup)
$PY $W/packed_train.py --tasks spiral --seeds 0 1 0 2 --steps $STEPS --log-every 2000 --out $W/check/packed_k4_s0102_20k
# 4. packed K = 4, mixed tasks, slot 0 = spiral seed 0 again
$PY $W/packed_train.py --tasks spiral e2/e2_uniform_pca/coefficients e8/e8_sphere4_pca/coefficients \
    e6/e6_exp_pca/coefficients --seeds 0 1 2 3 --steps $STEPS --log-every 2000 --out $W/check/packed_k4_mixed_20k
