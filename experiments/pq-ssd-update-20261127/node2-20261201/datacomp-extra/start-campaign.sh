#!/usr/bin/env bash
set -euo pipefail
d=$1
r=$2
v=$(dirname "$d")
source "$r/../node2-preflight-20261201/env.sh"
export PYTHONPATH="$v/datacomp/runtime:$r/src:$r/src/node2-20261201:$PYTHONPATH"
export TZ=America/Los_Angeles OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
exec 9>"$d/campaign.lock"
flock -n 9
printf '%s Waiting for verified deduplicated data.\n' "$(date -Is)"
exec 8<>"$d/prepare.lock"
flock 8
if ! grep -q '"state": "DATA_READY"' "$d/status.json"; then
  printf '%s Data preparation did not pass. See status.json.\n' "$(date -Is)" >&2
  exit 1
fi
build="$d/build-final"
mkdir "$build"
printf '%s Starting the guarded experiment.\n' "$(date -Is)"
exec bash "$r/src/node2-20261201/guard.sh" "$d" 32,34,36,38,40,42,44,46 nice -n 15 ionice -c3 bash -ec '
    python3 "$1/src/build.py" "$2" "$3"
    python3 "$1/src/campaign.py" "$1" "$2" "$3"
' -- "$d" "$r" "$build"
