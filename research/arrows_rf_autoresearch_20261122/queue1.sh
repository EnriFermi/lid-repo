#!/bin/bash
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1
P=/home/coder/project/lid-repo/.venv/bin/python
cd /home/coder/project/lid-repo/paper/notes/arrows_rf_autoresearch_20261122
while pgrep -f bench_queue.sh >/dev/null; do sleep 5; done
T="--bf16 --compile --channels-last --graph --eval --log-every 5000"
$P -u -B train.py --name f32_b1024 --arch '{"kind":"frozen","width":32}' --steps 25000 --batch 1024 $T > logs/f32_b1024.log 2>&1
$P -u -B train.py --name f32_b1024_px --arch '{"kind":"frozen","width":32,"precond":"pixel"}' --steps 25000 --batch 1024 $T > logs/f32_b1024_px.log 2>&1
$P -u -B train.py --name f32_b1024_pc --arch '{"kind":"frozen","width":32,"precond":"gauss"}' --steps 25000 --batch 1024 $T > logs/f32_b1024_pc.log 2>&1
