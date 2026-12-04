#!/usr/bin/env bash
set -euo pipefail

task_dir=$1
cpus=$2
shift 2

numa_available_kib() {
    awk '
        {field=$3; sub(/:$/, "", field); x[field]=$4}
        END {
            cache=x["FilePages"]-x["Shmem"]-x["Dirty"]-x["Writeback"]
            if (!("FilePages" in x))
                cache=x["Active(file)"]+x["Inactive(file)"]-x["Dirty"]-x["Writeback"]
            print x["MemFree"] + (cache > 0 ? cache : 0) + x["SReclaimable"]
        }
    ' /sys/devices/system/node/node0/meminfo
}

stop_for_memory() {
    local available=$1
    printf '%s NUMA0 memory stop, estimated available %s KiB (minimum 30 GiB)\n' \
        "$(TZ=America/Los_Angeles date -Is)" "$available" | tee -a "$task_dir/memory-stop.log"
}

available=$(numa_available_kib)
if ((available < 30*1024*1024)); then
    stop_for_memory "$available"
    exit 75
fi
setsid numactl --physcpubind="$cpus" --membind=0 "$@" &
child=$!
trap 'kill -TERM -- "-$child" 2>/dev/null || true' INT TERM HUP EXIT
while kill -0 "$child" 2>/dev/null; do
    available=$(numa_available_kib)
    if ((available < 30*1024*1024)); then
        stop_for_memory "$available"
        kill -TERM -- "-$child" 2>/dev/null || true
        exit 75
    fi
    sleep 5
done
wait "$child"
trap - INT TERM HUP EXIT
