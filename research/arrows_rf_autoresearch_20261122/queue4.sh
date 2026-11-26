#!/bin/bash
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1
P=/home/coder/project/lid-repo/.venv/bin/python
cd /home/coder/project/lid-repo/paper/notes/arrows_rf_autoresearch_20261122
T="--bf16 --compile --channels-last --graph --eval --log-every 5000"
A='{"kind":"unet","ch":32,"nres":1,"norm":"rms","precond":"pixel"}'
$P -u -B train.py --name u32_rms_px_b512 --arch "$A" --batch 512 $T --budget-seconds 500 > logs/u32_rms_px_b512.log 2>&1
$P -u -B train.py --name u32_rms_px_long --arch "$A" --batch 1024 $T --budget-seconds 1500 > logs/u32_rms_px_long.log 2>&1
