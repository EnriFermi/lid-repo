#!/bin/bash
# throughput of candidate architectures (run in isolation on GPU 0)
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1
P=/home/coder/project/lid-repo/.venv/bin/python
cd /home/coder/project/lid-repo/paper/notes/arrows_rf_autoresearch_20261122
$P -u -B bench.py --tag frozen32 --arch '{"kind":"frozen","width":32}' --batch 256 512 1024 2048 --steps 150 --eval
$P -u -B bench.py --tag frozen32_pc --arch '{"kind":"frozen","width":32,"precond":true}' --batch 1024 --steps 150
$P -u -B bench.py --tag unet32_gn --arch '{"kind":"unet","ch":32,"nres":1,"precond":true}' --batch 1024 --steps 150 --eval
$P -u -B bench.py --tag unet32_nogn --arch '{"kind":"unet","ch":32,"nres":1,"norm":false,"precond":true}' --batch 1024 --steps 150 --eval
$P -u -B bench.py --tag unet48_gn --arch '{"kind":"unet","ch":48,"nres":1,"precond":true}' --batch 1024 --steps 150 --eval
$P -u -B bench.py --tag unet64_gn --arch '{"kind":"unet","ch":64,"nres":1,"precond":true}' --batch 1024 --steps 150 --eval
