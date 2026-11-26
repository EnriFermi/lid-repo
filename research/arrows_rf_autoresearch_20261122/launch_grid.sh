#!/bin/bash
# Arrows beta x nu grid, one H100 (GPU 0). Resumable: re-running skips models with DONE.
# Start:  tmux new-session -d -s arrowsgrid /home/coder/project/lid-repo/paper/notes/arrows_rf_autoresearch_20261122/launch_grid.sh
# Stop:   tmux kill-session -t arrowsgrid      (the model in progress is lost and retrained on resume)
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1
cd /home/coder/project/lid-repo/paper/notes/arrows_rf_autoresearch_20261122
/home/coder/project/lid-repo/.venv/bin/python -u -B grid.py --recipe recipe_winner.json --out grid_runs \
  --n-test 2000 --probes 16 2>&1 | tee -a logs/grid.log
