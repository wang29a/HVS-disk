#!/usr/bin/env bash
set -euo pipefail
d=$1
r=$2
v=$(dirname "$d")
source "$r/../node2-preflight-20261201/env.sh"
export PYTHONPATH="$v/datacomp/runtime:$r/src:$r/src/node2-20261201:$PYTHONPATH"
export TZ=America/Los_Angeles OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
exec 9<>"$d/campaign.lock"
flock 9
test -s "$d/split-audit.json"
test -s "$d/split-identity.json"
exec bash "$r/src/node2-20261201/guard.sh" "$d" 32,34,36,38,40,42,44,46 nice -n 15 ionice -c3 python3 "$d/src/campaign.py" "$d" "$r" "$d/build-final"
