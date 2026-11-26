#!/bin/bash
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1
P=/home/coder/project/lid-repo/.venv/bin/python
cd /home/coder/project/lid-repo/paper/notes/arrows_rf_autoresearch_20261122
while pgrep -f queue1.sh >/dev/null; do sleep 5; done
T="--bf16 --compile --channels-last --graph --eval --log-every 5000 --budget-seconds 500"
PX='{"kind":"frozen","width":32,"precond":"pixel"}'
$P -u -B train.py --name px_b512 --arch "$PX" --batch 512 $T > logs/px_b512.log 2>&1
$P -u -B train.py --name px_lr1e3 --arch "$PX" --batch 1024 --lr 1e-3 $T > logs/px_lr1e3.log 2>&1
$P -u -B train.py --name px_w48 --arch '{"kind":"frozen","width":48,"precond":"pixel"}' --batch 1024 $T > logs/px_w48.log 2>&1
