#!/bin/bash
# equalize K within each (task, source) except spiral/spaghetti, compute the missing blocks, final report without new K
cd /home/coder/project/lid-repo/paper/notes/prior_pointiness_20261119/gent_grid_winner
PY="/home/coder/project/lid-repo/.venv/bin/python -B"
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
$PY loss_at_selected.py --stage equalize
$PY loss_at_selected.py --stage draws_hi > at_selected/logs/draws_hi_eq.log 2>&1 || { echo "draws_hi failed"; exit 1; }
$PY loss_at_selected.py --stage exact --workers 8 > at_selected/logs/exact_eq.log 2>&1
$PY loss_at_selected.py --stage report --kmax 1 > at_selected/logs/report_eq_final.log 2>&1
echo "driver_eq finished"
