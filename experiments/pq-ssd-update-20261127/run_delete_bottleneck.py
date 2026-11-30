"""Run the six paired deletion trials and two separate user-cycle profiles."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from prepare_laion2m import N
from prepare_smoke import digest, matrix, write_matrix
from run_laion2m_performance import records
from run_laion2m_pq_round2 import bind, command, profile_summary, stage_bytes, status
from run_laion2m_pq_round3 import settle_update
from run_laion2m_pq_round4 import staging
from run_laion2m_pq_round5 import staged_input, state_flags
from run_smoke import write


THREADS = (8, 16, 24)
METHODS = ("deg", "active")
POINTS = 2000


def cpu_ticks(cpus):
    wanted = {"cpu" + str(cpu) for cpu in cpus}
    with open("/proc/stat") as stream:
        lines = (line.split() for line in stream)
        fields = ([int(value) for value in line[1:9]] for line in lines if line[0] in wanted)
        ticks = [sum(values) for values in zip(*fields)]
    return sum(ticks), ticks[3] + ticks[4]


def utilization(before, after):
    total = after[0] - before[0]
    return (total - (after[1] - before[1])) / total


def bindings(threads):
    physical = list(range(72, 72 + threads))
    siblings = []
    for cpu in physical:
        path = Path("/sys/devices/system/cpu") / ("cpu" + str(cpu)) / "topology/thread_siblings_list"
        pair = [int(x) for x in path.read_text().strip().split(",")]
        if len(pair) != 2 or cpu not in pair or any(x in physical for x in pair if x != cpu):
            raise RuntimeError("unexpected physical-core/SMT mapping: " + str(pair))
        siblings.extend(x for x in pair if x != cpu)
    return physical, siblings


def run_with_smt_guard(args, label, argv, physical, siblings, measurement_hook=None, timed_interval=None):
    history = []
    while True:
        status(args, "CHECKING_CORES", case=label)
        before = [cpu_ticks(cpus) for cpus in (physical, siblings)]
        time.sleep(5)
        busy = [utilization(base, cpu_ticks(cpus)) for base, cpus in zip(before, (physical, siblings))]
        history.append(busy)
        write(args.output, label + "-preflight", history)
        if max(busy) <= 0.10:
            break
    status(args, "MEASURING", case=label)
    sibling_windows = []
    previous = cpu_ticks(siblings)
    start = time.monotonic()
    with (args.output / (label + ".log")).open("w") as log:
        argv = list(map(str, argv))
        print(json.dumps(argv), file=log, flush=True)
        if measurement_hook:
            measurement_hook()
        with subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT) as task:
            while True:
                try:
                    task.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
                now = time.monotonic()
                current = cpu_ticks(siblings)
                if now - start >= 1:
                    sibling_windows.append(dict(seconds=now - start, busy=utilization(previous, current),
                                                start=start, end=now))
                previous, start = current, now
                if task.poll() is not None:
                    if measurement_hook:
                        measurement_hook()
                    if task.returncode:
                        raise subprocess.CalledProcessError(task.returncode, argv)
                    break
    write(args.output, label + "-smt", sibling_windows)
    if timed_interval:
        start, end = timed_interval()
        sibling_windows = [w for w in sibling_windows if w["start"] < end and start < w["end"]]
    return max((row["busy"] for row in sibling_windows), default=0)


def cycle_category(stack):
    if not stack or all("[unknown]" in frame for frame in stack):
        return "符号未知"
    leaf = stack[0].lower()
    callers = " ".join(stack[:8]).lower()
    for keys, category in (
        (("malloc", "calloc", "realloc", "operator new", "operator delete", "tcache_", "_int_free", "je_free", "sdalloc", "dalloc", "__libc_free", " free+", " free ("), "分配与释放"),
        (("memcpy", "memmove", "memset"), "复制与清零"),
        (("pthread_rwlock", "pthread_mutex", "lll_lock", "libgomp", "gomp_"), "锁与线程调度"),
    ):
        if any(key in leaf for key in keys):
            return category
    for keys, category in (
        (("get_use_range", "solve_interval", "mergeintervals", "active_interval", "merge_two",
          "::intersection(", "::intersection+", "pruning_semantics::solve"), "区间计算"),
        (("pq_l2", "compute_distances_alltoall", "::l2(", "::l2+", "::active_l2", "sqrt"), "距离计算"),
        (("io_getevents", "io_submit", "read_requests", "linuxalignedfilereader::"), "用户态 I/O 路径"),
        (("prune_impl", "prune_detailed", "pareto_order", "skyline"), "Pareto 与剪枝其他"),
        (("context::", "pagestore::", "dualupdate::edges", "dualupdate::neighbors"), "页管理与图访问"),
    ):
        if any(key in callers for key in keys):
            return category
    return "其余用户态"


def prepare(args):
    ordered = args.inputs / "delete-order.bin"
    frozen = json.loads((args.inputs / "identity.json").read_text())["delete_trace_sha256"]
    if digest(ordered) != frozen:
        raise RuntimeError("frozen deletion order changed")
    ids = matrix(ordered, "<u4")[:POINTS]
    historical = matrix(args.frozen / "delete-01-0.bin", "<u4")[:POINTS]
    if len(np.unique(ids)) != POINTS or np.any(ids >= N) or not np.array_equal(ids, historical):
        raise RuntimeError("deletion prefix differs from the fifth-round first batch")
    trajectory = args.output / "delete.bin"
    write_matrix(trajectory, ids)
    plan = args.output / "delete.txt"
    plan.write_text(f"1 delete {trajectory} -\n", encoding="ascii")
    write(args.output, "inputs", dict(
        nodes=N, deleted=POINTS, trajectory_sha256=digest(trajectory), full_trajectory_sha256=frozen,
        frozen=str(args.frozen), source=json.loads((args.frozen / "delete-dense/identity.json").read_text()),
        driver_sha256=digest(args.driver), device="nvme3n1", pq_kib=4, pq_cache_percent=0,
        center_delta=True, expanded_only_k=40, cpu_bindings={t: bindings(t) for t in THREADS},
    ))
    return plan


def measure(args, plan, method, threads, sample):
    name = f"{method}-t{threads}" + ("-cycles" if sample else "")
    saved = args.output / (name + "-result.json")
    if saved.exists():
        return json.loads(saved.read_text())
    physical, siblings = bindings(threads)
    attempt = 0
    while True:
        attempt += 1
        label = name if attempt == 1 else f"{name}-retry{attempt-1}"
        raw = args.output / (label + ".jsonl")
        if raw.exists():
            raise RuntimeError("previous incomplete trial exists: " + str(raw))
        # Leave space for filesystem metadata and small concurrent allocations.
        staged_bytes = stage_bytes(args, N) + 256 * 2**20
        with staging(args, "delete-bottleneck-" + label, staged_bytes) as image:
            status(args, "STAGING", case=label)
            staged_input(args, image, "delete", args.frozen / "delete-dense", args.frozen)
            flags = state_flags(image) + ["--report-delete-indegree", "--report-entry-set", "--merge-threads", threads]
            if method == "active":
                flags += ["--expanded-only-prefilter", "--delete-prefilter", 40]
            prefix = bind(f"{physical[0]}-{physical[-1]}", 3)
            driver = args.driver
            if sample:
                driver = args.driver.with_name("cycle-driver")
                flags += ["--detail-profile"]
                prefix += ["perf", "record", "--clockid", "mono", "-e", "cycles:u", "-F", 97,
                           "--call-graph", "dwarf,8192", "-o", args.output / (label + ".perf.data"), "--"]
            else:
                flags += ["--repair-stage-profile"]
            settle_update(args, image, label)
            replay = argparse.Namespace(driver=driver)
            smt = run_with_smt_guard(args, label, prefix + command(replay, image, plan, raw, flags,
                                                                 10 if method == "active" else 0), physical, siblings)
            if smt > 0.10:
                continue
            updates, audits = records(raw, "delete", POINTS, 1)
            result = dict(update=updates[0], audit=audits[0], graph_sha256=digest(image / "graph.pages"),
                          driver_sha256=digest(driver),
                          core_sibling_peak=smt, label=label)
            update = result["update"]
            if update["merge_threads"] != threads or update["pq_page_bytes"] != 4096 or update["shared_cache_bytes"]:
                raise RuntimeError("wrong deletion geometry, cache budget, or team size")
            if not sample and sum(update["repair_tier_nodes"]) != update["repair_nodes"]:
                raise RuntimeError("per-node repair coverage differs from the repair plan")
        if sample:
            status(args, "PARSING_CYCLES", case=label)
            result["cycles"] = profile_summary(args, label, update, cycle_category)
        write(args.output, name + "-result", result)
        return result


def validate(results, method):
    trials = results[method]
    base = trials["8"]
    for trial in trials.values():
        if trial["audit"] != base["audit"] or trial["graph_sha256"] != base["graph_sha256"]:
            raise RuntimeError(method + " has different output with thread count or profiling")
        if trial["update"]["repair_nodes"] != base["update"]["repair_nodes"]:
            raise RuntimeError(method + " has different repair counts")


def main():
    parser = argparse.ArgumentParser()
    for name in ("output", "inputs", "lock", "stage", "driver"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    args.frozen = args.inputs / "measurements/pq-update-round5-20261129"
    plan = prepare(args)
    results = {method: {} for method in METHODS}
    try:
        for threads in THREADS:
            for method in METHODS:
                results[method][str(threads)] = measure(args, plan, method, threads, sample=False)
                write(args.output, "results", results)
        for method in METHODS:
            results[method]["cycles"] = measure(args, plan, method, 8, sample=True)
            validate(results, method)
            write(args.output, "results", results)
    except Exception as error:
        status(args, "STOPPED", error=str(error))
        raise
    status(args, "COMPLETE", result=str(args.output / "results.json"))


if __name__ == "__main__":
    main()
