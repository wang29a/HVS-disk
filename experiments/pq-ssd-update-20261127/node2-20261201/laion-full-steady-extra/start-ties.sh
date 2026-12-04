#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ../node2-preflight-20261201/env.sh
export PYTHONPATH="$PWD/src:$PYTHONPATH" OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
bash src/node2-20261201/guard.sh "$PWD/analysis" 16,18,20,22 bash -ec '
    python3 src/node2-20261201/build_ties.py "$PWD"
    python3 src/node2-20261201/ties.py "$PWD/analysis/ties" "$PWD/analysis/recall-trace-driver"
'
