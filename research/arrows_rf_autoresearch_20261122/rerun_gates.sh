#!/bin/bash
# G0, G1, G2 and the nu = inf score diagnostic with the corrected solver (Newton safeguard fix, 2026-11-22 04:35 UTC).
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1
cd /home/coder/project/lid-repo/paper/notes/arrows_rf_autoresearch_20261122
PY="/home/coder/project/lid-repo/.venv/bin/python -u -B"
$PY test_posterior.py g0 > logs/g0.log 2>&1
$PY test_posterior.py g2 --mode full3072 > logs/g2_full3072.log 2>&1 &
$PY test_posterior.py g2 --mode scan > logs/g2_scan.log 2>&1 &
$PY g1_losses.py > logs/g1.log 2>&1
$PY diag_score_ninf.py 8 inf 48 > logs/diag_score_b8_ninf.log 2>&1
wait
