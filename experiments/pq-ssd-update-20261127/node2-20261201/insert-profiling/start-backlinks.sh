#!/usr/bin/env bash
set -euo pipefail
r=$1
method=${2:-G3-final}
d="$r/analysis/insert-depth-20261202"
cd "$r"
source ../node2-preflight-20261201/env.sh
export TZ=America/Los_Angeles OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$r/src:$PYTHONPATH"
src="$r/src/node2-20261201/insert-profiling"
out="$d/profile-backlinks"
if [[ "$method" == G1 ]]; then
    out="$d/profile-backlinks-g1"
fi
mkdir "$out"
exec 9>"$d/profile.lock"
flock -n 9
exec bash "$d/profile-guard.sh" "$out" 16,18,20,22,24,26,28,30 bash -ec '
    numactl --physcpubind=16 --membind=0 python3 "$1/build_backlinks.py" "$2" "$3/build"
    python3 "$1/profile_backlinks.py" "$2" "$3" "$3/build/driver" "$4"
' -- "$src" "$r" "$out" "$method"
