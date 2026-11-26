#!/bin/bash
# one-time test evaluation of the base and the frozen winner (u32_rms_px_b512), after the rate benchmarks
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1
P=/home/coder/project/lid-repo/.venv/bin/python
cd /home/coder/project/lid-repo/paper/notes/arrows_rf_autoresearch_20261122
while pgrep -f bench_grid.sh >/dev/null; do sleep 5; done
$P -u -B test_eval.py runs/base runs/u32_rms_px_b512 > logs/test_eval.log 2>&1
