#!/usr/bin/env bash
set -euo pipefail
r=$1
work=$2
src=$3
prior="$r/analysis/insert-depth-20261202"
out="$prior/repeat-2m-20261203"
source "$r/../node2-preflight-20261201/env.sh"
export TZ=America/Los_Angeles OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
export PYTHONPATH="$r/src:$r/src/node2-20261201:$PYTHONPATH"
mkdir -p "$out"
exec 9>"$out/queue.lock"
flock -n 9
if [[ ! -f "$out/status.json" ]]; then
    printf '{"state":"WAITING_FOR_ORIGINAL_SSD_SWEEP"}\n' > "$out/status.json"
fi
printf '%s Waiting for the original SSD sweep to release nvme0n1.\n' "$(date -Is)"
exec 8<>"$prior/sweep.lock"
flock 8
if ! grep -q '"state": "SWEEP_COMPLETE"' "$prior/sweep/status.json"; then
    printf '{"state":"STOPPED","error":"Original sweep exited before a successful finish."}\n' > "$out/status.json"
    printf '%s Original sweep exited before a successful finish.\n' "$(date -Is)" >&2
    exit 1
fi
mkdir -p "$work"
printf '%s Starting the 18 seeded 2M cases.\n' "$(date -Is)"
exec bash "$r/src/node2-20261201/guard.sh" "$out" 0,2,4,6,8,10,12,14 \
    python3 "$src/repeat.py" "$r" "$out" "$work"
