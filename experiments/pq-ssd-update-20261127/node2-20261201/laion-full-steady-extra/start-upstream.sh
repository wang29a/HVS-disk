#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ../node2-preflight-20261201/env.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
coords=../node2-preflight-20261201/frozen-view/rebuild/xy.pages
exec bash src/node2-20261201/guard.sh "$PWD/analysis" 24,26 \
  python3 src/node2-20261201/upstream.py "$PWD/analysis/upstream" "$coords"
