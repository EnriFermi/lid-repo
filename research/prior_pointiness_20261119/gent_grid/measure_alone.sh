#!/usr/bin/env bash
# Throughput on an otherwise idle GPU 0: canonical trainer (alone and 18-way saturated) vs packs.
# Each line of the output is one JSON record from bench_throughput.py; run only when no other GPU jobs run.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
W=/home/coder/project/lid-repo/worktrees/lid-gent-flow-20261120
PY=/home/coder/project/lid-repo/.venv/bin/python
B="$PY $HERE/bench_throughput.py --code-root $W"
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2
cd "$W"
if [ "$(pgrep -fc 'prior_pointiness_20261119/.*/(run_cell|run_pack)\.py' || true)" != "0" ]; then
    echo "other benchmark jobs are running; refusing to measure" >&2; exit 1
fi
STEPS=${STEPS:-3000}
run() { "$@" 2>&1 | grep '^{' || true; }
echo "# canonical, one process alone"
run $B --mode single --variant rf --steps $STEPS
run $B --mode single --variant gent --groups 2 --steps $STEPS
echo "# canonical, 18 processes at once (aggregate = sum of model_steps_per_s)"
for i in $(seq 18); do run $B --mode single --variant gent --groups 2 --steps $STEPS & done; wait
echo "# packs alone (K = 1: one model through the packed loop, no per-step host sync)"
run $B --mode pack --variant rf --k 1 --steps $STEPS
run $B --mode pack --variant gent --k 1 --groups 2 --steps $STEPS
run $B --mode pack --variant rf --k 35 --steps $STEPS
run $B --mode pack --variant gent --k 147 --groups 21 --steps $STEPS
run $B --mode pack --variant gent --k 49 --groups 7 --steps $STEPS
echo "# two packs at once (aggregate = sum)"
for i in 1 2; do run $B --mode pack --variant gent --k 74 --groups 21 --steps $STEPS & done; wait
for i in 1 2; do run $B --mode pack --variant gent --k 147 --groups 21 --steps $STEPS & done; wait
echo "# selection/test inference per cell (phase 2): one process, then 8 at once"
CK=${CK:?set CK to a two-head model.pt}
I="$PY $HERE/bench_inference.py --code-root $W --checkpoint $CK"
run $I
for i in $(seq 8); do run $I & done; wait
