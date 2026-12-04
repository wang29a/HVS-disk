#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ../node2-preflight-20261201/env.sh
export PYTHONPATH="$PWD/src:$PYTHONPATH" OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
exec 9>"$PWD/queue.lock"
flock -n 9
bash src/node2-20261201/guard.sh "$PWD/results" 0,2,4,6,8,10,12,14 \
  python3 src/node2-20261201/steady.py "$PWD"
