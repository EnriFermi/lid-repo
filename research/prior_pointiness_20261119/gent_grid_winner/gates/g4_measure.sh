#!/bin/bash
# G4: aggregate training throughput of two-head winner packs (K models x batch 4096), GPU otherwise idle.
# usage: g4_measure.sh <machine> <gent_grid_winner dir> <code root> <data root> <python> K [K ...]
M=$1; ROOT=$2; CODE=$3; DATA=$4; PY=$5; shift 5
cd $CODE
for K in "$@"; do
  J=$ROOT/gates/g4/measure_K$K/jobs.json
  PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 \
    $PY -B $ROOT/run_pack.py --code-root $CODE --jobs $J --canonical-root $DATA --steps 100000 --measure 400 --machine $M 2>&1 \
    | grep '"measured"' | sed "s/^/{\"machine\": \"$M\", \"rec\": /; s/\$/}/" >> $ROOT/gates/g4/throughput.jsonl
  tail -1 $ROOT/gates/g4/throughput.jsonl | cut -c1-400
done
