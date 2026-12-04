#!/usr/bin/env bash
set -euo pipefail
r=$1
src="$r/src/node2-20261201/pq-placement-20261203"
out="$r/analysis/pq-placement-20261203"
source "$r/../node2-preflight-20261201/env.sh"
export TZ=America/Los_Angeles OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
export PYTHONPATH="$r/src/node2-20261201/insert-profiling:$r/src:$r/src/node2-20261201:$PYTHONPATH"
exec 9>"$out/queue.lock"
flock -n 9
build="$out/build-final"
mkdir -p "$build"
exec bash "$r/src/node2-20261201/guard.sh" "$out" 16,18,20,22,24,26,28,30 bash -ec '
    if [[ ! -x "$4/driver" ]]; then
        numactl --physcpubind=16 --membind=0 python3 "$1/build.py" "$2" "$4"
    fi
    if [[ ! -x "$4/greedy" ]]; then
        numactl --physcpubind=16 --membind=0 g++ -Wall -Wextra -O3 -std=c++17 "$1/greedy.cpp" -o "$4/greedy"
    fi
    printf "%s Starting the DRAM experiment.\n" "$(date -Is)"
    python3 "$1/run.py" "$2" "$3" "$4"
' -- "$src" "$r" "$out" "$build"
