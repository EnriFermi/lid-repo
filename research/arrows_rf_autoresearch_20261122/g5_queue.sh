#!/bin/bash
# G5: 3 cells x {corrected analytic part, no analytic part} (+ b8_ninf with the current Gaussian part), winner recipe,
# seed 0, then selection-image evaluation (g5_eval.py). Runs sequentially on GPU 0.
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1
cd /home/coder/project/lid-repo/paper/notes/arrows_rf_autoresearch_20261122
PY="/home/coder/project/lid-repo/.venv/bin/python -u -B"
REC="--steps 27400 --batch 512 --lr 3e-4 --warmup 0.02 --final-ratio 0.01 --ema-decay 0.9998 --ema-start 0.75 --wd 1e-6 --clip 1.0 --bf16 --compile --channels-last --graph --seed 0 --out runs_gp"
for job in "8:inf pixel_gent" "2:2.5 pixel_gent" "8:inf none" "2:2.5 none" "2:inf none" "8:inf pixel" "2:inf pixel_gent"; do
  set -- $job; cell=$1; pre=$2; b=${cell%:*}; n=${cell#*:}; name=b${b}_n${n}_${pre}
  if [ ! -f runs_gp/$name/g5_eval.json ]; then
    [ -f runs_gp/$name/model.pt ] || $PY model_gp.py train --cell $cell --precond $pre --name $name $REC > logs/g5_$name.log 2>&1
    $PY g5_eval.py runs_gp/$name $b $n >> logs/g5_$name.log 2>&1
  fi
done
[ -f grid_runs/b2_n2.5/seed0/g5_eval.json ] || $PY g5_eval.py grid_runs/b2_n2.5/seed0 2 2.5 > logs/g5_grid_b2_n2.5_pixel.log 2>&1
