#!/usr/bin/env bash
set -euo pipefail
d=$1
r=$2
v=$(dirname "$d")
source "$r/../node2-preflight-20261201/env.sh"
export PYTHONPATH="$v/datacomp/runtime:$r/src:$PYTHONPATH"
export TZ=America/Los_Angeles OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
exec 9>"$d/prepare.lock"
flock -n 9
exec bash "$r/src/node2-20261201/guard.sh" "$d" 32 nice -n 15 ionice -c3 python3 "$d/src/prepare.py" "$v/datacomp/small" "$d" "$d/prepare-scratch"
