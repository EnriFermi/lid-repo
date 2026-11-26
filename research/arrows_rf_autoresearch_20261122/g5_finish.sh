#!/bin/bash
# Evaluate the job whose queue was stopped mid-training (b2_n2.5_pixel_gent) and the grid's current-part b2_n2.5 model.
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1
cd /home/coder/project/lid-repo/paper/notes/arrows_rf_autoresearch_20261122
PY="/home/coder/project/lid-repo/.venv/bin/python -u -B"
until [ -f runs_gp/b2_n2.5_pixel_gent/model.pt ]; do sleep 20; done; sleep 20
$PY g5_eval.py runs_gp/b2_n2.5_pixel_gent 2 2.5 >> logs/g5_b2_n2.5_pixel_gent.log 2>&1
[ -f grid_runs/b2_n2.5/seed0/g5_eval.json ] || $PY g5_eval.py grid_runs/b2_n2.5/seed0 2 2.5 > logs/g5_grid_b2_n2.5_pixel.log 2>&1
