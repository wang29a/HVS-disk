#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ../node2-preflight-20261201/env.sh
export TZ=America/Los_Angeles OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD/src:$PWD/src/node2-20261201:$PYTHONPATH"
d="$PWD/analysis/steady-pq-supplement"
exec 9>"$d/queue.lock"
flock -n 9
printf '%s Collecting primary PQ counts, replay queued after the primary run.\n' "$(date -Is)"
while tmux has-session -t hvs-node2-steady-dedup 2>/dev/null; do
    python3 src/node2-20261201/steady_pq_supplement.py "$PWD" --collect
    sleep 45
done
python3 src/node2-20261201/steady_pq_supplement.py "$PWD" --collect
if ! grep -q '"state": "COMPLETE"' results/status.json; then
    printf '%s Primary run did not finish successfully. See results/status.json.\n' "$(date -Is)" >&2
    exit 1
fi
export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8
exec bash src/node2-20261201/guard.sh "$d" 0,2,4,6,8,10,12,14 \
    python3 src/node2-20261201/steady_pq_supplement.py "$PWD"
