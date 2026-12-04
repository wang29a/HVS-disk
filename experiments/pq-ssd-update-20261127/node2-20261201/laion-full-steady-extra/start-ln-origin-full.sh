#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ../node2-preflight-20261201/env.sh
export TZ=America/Los_Angeles OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYTHONPATH="/vol00/WUS4BB076D7P3E3/wangzheng/datacomp/runtime:$PYTHONPATH"
dest="$PWD/analysis/ln-origin-full"
exec 9>"$dest/queue.lock"
flock -n 9
exec numactl --physcpubind=24,26 --membind=0 bash src/node2-20261201/guard.sh "$dest" 24,26 \
  python3 src/node2-20261201/ln_origin.py "$dest" "$PWD/analysis/upstream" \
  "$PWD/../node2-preflight-20261201/frozen-view/rebuild/xy.pages" "$PWD/inputs/ln-duplicate-group.bin" \
  "$PWD/inputs/input-identity.json" "$PWD/inputs/trajectory.json"
