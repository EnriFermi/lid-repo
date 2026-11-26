#!/bin/bash
# sustained training rates of the grid recipe (batch 512) for a Gaussian, a generalized-t and the ball cell
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1
P=/home/coder/project/lid-repo/.venv/bin/python
cd /home/coder/project/lid-repo/paper/notes/arrows_rf_autoresearch_20261122
until [ -f runs/u32_rms_px_long/eval.json ]; do sleep 5; done
A='{"kind":"unet","ch":32,"nres":1,"norm":"rms","precond":"pixel"}'
$P -u -B bench.py --tag grid_gauss --arch "$A" --batch 512 --steps 3000 --eval
$P -u -B bench.py --tag grid_gent_b3_n5 --arch "$A" --batch 512 --steps 3000 --beta 3 --nu 5
$P -u -B bench.py --tag grid_gent_b8_n2.5 --arch "$A" --batch 512 --steps 3000 --beta 8 --nu 2.5
$P -u -B bench.py --tag grid_ball --arch "$A" --batch 512 --steps 3000 --beta inf --nu inf
