#!/bin/bash
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1
P=/home/coder/project/lid-repo/.venv/bin/python
cd /home/coder/project/lid-repo/paper/notes/arrows_rf_autoresearch_20261122
while kill -0 3361337 2>/dev/null; do sleep 5; done
T="--bf16 --compile --channels-last --graph --eval --log-every 5000 --budget-seconds 500"
$P -u -B train.py --name u32_rms_px --arch '{"kind":"unet","ch":32,"nres":1,"norm":"rms","precond":"pixel"}' --batch 1024 $T > logs/u32_rms_px.log 2>&1
$P -u -B train.py --name f32_px_loglam --arch '{"kind":"frozen","width":32,"cond":"loglam","precond":"pixel"}' --batch 1024 $T > logs/f32_px_loglam.log 2>&1
$P -u -B train.py --name u32_gn_px --arch '{"kind":"unet","ch":32,"nres":1,"norm":"gn","precond":"pixel"}' --batch 1024 $T > logs/u32_gn_px.log 2>&1
