#!/bin/bash
# Arrows beta x nu grid v2 (corrected analytic part per noise law), one H100 (GPU 0). Resumable (DONE files).
# Start:  tmux new-session -d -s arrowsgrid /home/coder/project/lid-repo/paper/notes/arrows_rf_autoresearch_20261122/launch_grid_v2.sh
# Smoke:  OUT=runs_smoke_v2 LOG=logs/smoke_grid_v2.log ./launch_grid_v2.sh --steps 500 --sources 8:inf,inf:inf --seeds 0
# Stop:   tmux kill-session -t arrowsgrid      (the model in progress is lost and retrained on resume)
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1
cd /home/coder/project/lid-repo/paper/notes/arrows_rf_autoresearch_20261122
OUT=${OUT:-grid_runs_v2}; LOG=${LOG:-logs/grid_v2.log}
/home/coder/project/lid-repo/.venv/bin/python -u -B grid_v2.py --recipe recipe_grid_v2.json --out "$OUT" \
  --n-test 2000 --probes 16 "$@" 2>&1 | tee -a "$LOG"
