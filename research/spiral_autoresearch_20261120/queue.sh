#!/usr/bin/env bash
# Run train.py configurations ONE AT A TIME on GPU 0 (each measures its own alone-throughput in-process and sets
# steps = floor(budget * rate)). Usage: queue.sh <file with one "name|args" per line> <budget seconds>
set -uo pipefail
HERE=/home/coder/project/lid-repo/paper/notes/spiral_autoresearch_20261120
cd /home/coder/project/lid-repo
export PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=0
LIST=$1; BUDGET=$2
while IFS='|' read -r name args; do
    [[ -z "$name" || "$name" == \#* ]] && continue
    if [[ -f $HERE/runs/$name/result.json ]]; then echo "skip $name"; continue; fi
    echo "=== $name ($args) $(date -u +%H:%M:%S)"
    .venv/bin/python -B $HERE/train.py --name "$name" --budget "$BUDGET" --log-every 20000 $args \
        > $HERE/logs/$name.log 2>&1
    tail -1 $HERE/logs/$name.log | cut -c1-400
done < "$LIST"
