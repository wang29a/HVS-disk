#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
while tmux has-session -t hvs-node2-steady-dedup 2>/dev/null; do sleep 30; done
grep -q '"state": "COMPLETE"' results/status.json
exec python3 src/node2-20261201/plot_steady.py "$PWD/results"
