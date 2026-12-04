#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ../node2-preflight-20261201/env.sh
export TZ=America/Los_Angeles
export PYTHONPATH="/vol00/WUS4BB076D7P3E3/wangzheng/datacomp/runtime:$PYTHONPATH"
while :; do
    if [[ -s analysis/ties/tie-results.csv && -s analysis/upstream/upstream-results.json ]]; then
        exec python3 src/node2-20261201/report_analyses.py "$PWD/analysis"
    fi
    if [[ ! -s analysis/ties/tie-results.csv ]] && ! tmux has-session -t hvs-node2-recall-ties 2>/dev/null; then
        printf '召回分析停止，见 analysis/ties.log\n' >&2
        exit 1
    fi
    if [[ ! -s analysis/upstream/upstream-results.json ]] && ! tmux has-session -t hvs-node2-ln-source 2>/dev/null; then
        printf '来源核查停止，见 analysis/upstream.log\n' >&2
        exit 1
    fi
    sleep 30
done
