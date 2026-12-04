#!/usr/bin/env bash
set -euo pipefail

cd "$1"
source ../node2-preflight-20261201/env.sh
export TZ=America/Los_Angeles OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD/src:$PWD/src/node2-20261201:$PYTHONPATH"

output="$PWD/analysis/steady-pq-supplement"
mkdir -p "$output"
exec 9>"$output/queue.lock"
flock -n 9
printf '%s Starting G1 final-only BFS pair replay on NUMA0.\n' "$(date -Is)"
# The launch shell retains its cpuset until the guard binds the replay.
exec bash src/node2-20261201/guard.sh "$output" 0,2,4,6,8,10,12,14 \
    python3 src/node2-20261201/steady_pq_supplement.py "$PWD" --g1-final-only
