"""Compare deletion distance kernels on node3 and measure the raw random-read ceiling."""

import argparse
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np

from prepare_laion2m import N
from prepare_smoke import digest, matrix
from run_delete_bottleneck import bindings, prepare, run_with_smt_guard
from run_delete_mixed_dram import LIMITED, METHODS
from run_laion2m_performance import check_layout, records
from run_laion2m_pq_round2 import PMEM, bind, command, stage_bytes, status
from run_laion2m_pq_round3 import settle_update
from run_laion2m_pq_round4 import staging
from run_laion2m_pq_round5 import PREP, staged_input, state_flags
from run_laion2m_pq_round6 import exact_metrics, prepare_image
from run_laion2m_updates import DEVICE
from run_matched_gate import read_port_layout
from run_smoke import execute, write


def read_block_stats():
    return [int(value) for value in DEVICE.read_text().split()]


def next_attempt(output, name, suffix):
    attempt = 0
    while True:
        label = name if attempt == 0 else f"{name}-retry{attempt}"
        if not (output / (label + suffix)).exists():
            return label
        attempt += 1


def run_micro(args):
    path = args.output / "micro.json"
    if path.is_file():
        return
    argv = bind("72", 3) + [args.driver.with_name("microbench"), args.inputs / "shared/xy.pages", N]
    physical, siblings = bindings(8)
    while True:
        label = next_attempt(args.output, "micro-distance", ".log")
        busy = run_with_smt_guard(args, label, argv, physical[:1], siblings[:1])
        if busy <= .10:
            data = json.loads((args.output / (label + ".log")).read_text().splitlines()[-1])
            if not all(r["scalar_checksum"] == data["warm_checksums"][0] and
                       r["simd_checksum"] == data["warm_checksums"][1] for r in data["rounds"]):
                raise RuntimeError("microbench checksum differs between repeats")
            data["valid_case"] = label
            write(args.output, "micro", data)
            return


def quality(args):
    root = args.output / "quality"
    root.mkdir(exist_ok=True)
    result = {}
    reference = args.inputs / "measurements/delete-mixed-dram-20261129/quality"
    base_data = json.loads((reference / "quality.json").read_text())
    fixture = args.inputs / "measurements/pq-update-round8-20261129/quality-fixture"
    deleted = matrix(fixture / "delete.bin", "<u4")
    live = np.load(fixture / "live.npy")
    if deleted.size != 1000 or len(live) != 99000:
        raise RuntimeError("incorrect frozen quality dataset size")
    remap = {int(v): i for i, v in enumerate(live)}
    query = args.experiment / "followup-aligned/g2-report"
    start = args.experiment / "followup-aligned/g2-full"
    for method, angle in METHODS:
        base = base_data[method]["a"]
        result[method] = {"scalar": dict(metrics=base["metrics"], audit=base["audit"])}
        for mode in ("scalar", "simd"):
            work = root / (method + "-" + mode)
            completed = work / "result.json"
            if completed.exists():
                result[method][mode] = json.loads(completed.read_text())
                continue
            image, flags = prepare_image(start, work)
            raw = work / "update.jsonl"
            plan = work / "delete.txt"
            plan.write_text(f"1 delete {fixture / 'delete.bin'} -\n")
            final = work / "updated"
            flags += ["--report-delete-indegree", "--report-entry-set", "--merge-threads", 8, "--dram-export", final]
            if angle:
                flags += LIMITED
            if mode == "simd":
                flags += ["--repair-simd-exact"]
            else:
                flags += ["--repair-scalar-exact"]
            execute(work / "update.log", PREP + command(args, image, plan, raw, flags, angle, device=PMEM), os.environ)
            updates, audits = records(raw, "delete", 1000, 1)
            if updates[0]["repair_simd_exact"] != (mode == "simd"):
                raise RuntimeError("unexpected DRAM distance mode")
            identity = {f: digest(final / f) for f in ("graph.pages", "index.meta")}
            if mode == "scalar":
                for f, sha in identity.items():
                    if sha != digest(reference / (method + "-a") / "updated" / f):
                        raise RuntimeError("scalar quality graph does not reproduce the frozen reference")
                measured = dict(metrics=base["metrics"], audit=audits[0], sha256=identity)
            else:
                entries, graph = read_port_layout(final)
                if any(i not in remap for i in entries) or any(graph[i] for i in deleted.ravel()):
                    raise RuntimeError("deleted entry or graph row was retained")
                compacted = ([remap[e] for e in entries],
                             [{remap[v]: alpha for v, alpha in graph[i].items()} for i in live])
                score = exact_metrics(args, work, fixture / "coordinates.pages", compacted, query, truth=fixture)
                changes = {}
                for alpha, ref in base["metrics"].items():
                    a, b = ref["expanded"], score[alpha]["expanded"]
                    if a is None or b is None:
                        raise RuntimeError("95% recall outside measured search-depth interval")
                    changes[alpha] = b / a - 1
                measured = dict(metrics=score, audit=audits[0], sha256=identity, changes=changes,
                                same_graph=identity == result[method]["scalar"]["sha256"])
            result[method][mode] = measured
            write(work, "result", measured)
        write(root, "quality", result)


def measure_delete(args, image, pristine, plan, method, angle, threads, mode):
    name = f"delete-{method}-{threads}-{mode}"
    saved = args.output / (name + "-result.json")
    if saved.is_file():
        return json.loads(saved.read_text())
    physical, siblings = bindings(threads)
    expected = digest(pristine)
    while True:
        label = next_attempt(args.output, name, ".log")
        raw = args.output / (label + ".jsonl")
        graph = image / "graph.pages"
        shutil.copyfile(pristine, graph)
        if digest(graph) != expected:
            raise RuntimeError("copied topology does not match initial identity")
        flags = state_flags(image) + ["--merge-threads", threads, "--report-delete-indegree", "--report-entry-set",
                                      "--repair-stage-profile"]
        if angle:
            flags += LIMITED
        if mode == "simd":
            flags += ["--repair-simd-exact"]
        else:
            flags += ["--repair-scalar-exact"]
        settle_update(args, image, label)
        prefix = bind(f"72-{71 + threads}", 3)
        smt = run_with_smt_guard(args, label, prefix + command(args, image, plan, raw, flags, angle), physical, siblings)
        if smt > .10:
            continue
        updates, audits = records(raw, "delete", 2000, 1)
        row = updates[0]
        if (row["repair_simd_exact"] != (mode == "simd") or row["merge_threads"] != threads or
                row["repair_nodes"] != 55907 or row["pq_page_bytes"] != 4096 or row["shared_cache_bytes"]):
            raise RuntimeError("unexpected SSD replay geometry or repair coverage")
        result = dict(raw=row, audit=audits[0], graph_sha256=digest(graph), label=label, smt_peak=smt)
        write(args.output, name + "-result", result)
        return result


def fio_read(args, data, jobs, depth, variant):
    name = f"fio-{variant}-{jobs}x{depth}"
    outfile = args.output / (name + "-result.json")
    if outfile.is_file():
        return json.loads(outfile.read_text())
    physical, siblings = bindings(jobs)
    while True:
        label = next_attempt(args.output, name, ".log")
        raw = args.output / (label + ".json")
        cores = f"72-{71 + jobs}"
        argv = bind(cores, 3) + [
            "fio", "--readonly", "--name=nvme3-read-8k", "--filename=" + str(data), "--allow_file_create=0",
            "--ioengine=libaio", "--rw=randread", "--bs=8k", "--direct=1", "--invalidate=0",
            "--numjobs=" + str(jobs), "--iodepth=" + str(depth), "--thread=1", "--group_reporting=1",
            "--cpus_allowed=" + cores, "--cpus_allowed_policy=split", "--norandommap=1", "--randrepeat=1",
            "--size=" + str(data.stat().st_size), "--time_based", "--runtime=12", "--ramp_time=3",
            "--output-format=json", "--output=" + str(raw),
        ]
        block_samples = []
        def capture_device():
            block_samples.append((time.monotonic(), read_block_stats()))

        smt = run_with_smt_guard(args, label, argv, physical, siblings, measurement_hook=capture_device)
        if smt > .10:
            continue
        (start, before), (end, after) = block_samples
        report = json.loads(raw.read_text())
        stats, = report["jobs"]
        reads = stats["read"]
        units = next((v for k, v in reads.items() if k.startswith("clat_")), {})
        device = next((v for v in report.get("disk_util", []) if v["name"] == "nvme3n1"), None)
        if stats["error"] or reads["iops"] <= 0 or stats["write"]["io_bytes"] or stats["trim"]["io_bytes"]:
            raise RuntimeError("expected a successful read-only fio run")
        result = dict(label=label, jobs=jobs, depth_per_job=depth, nominal_depth=jobs * depth, variant=variant,
                      iops=reads["iops"], bandwidth_kib_s=reads["bw"], fio_runtime_ms=reads["runtime"],
                      clat=units, device=device, device_delta={"reads": after[0] - before[0],
                      "writes": after[4] - before[4], "weighted_ms": after[10] - before[10],
                      "probe_seconds": end - start}, smt_peak=smt)
        write(args.output, name + "-result", result)
        return result


def ssd(args):
    plan = prepare(args)
    run_micro(args)
    pristine = check_layout(args.inputs, "delete", "off") / "graph.pages"
    size = stage_bytes(args, N) + 256 * 2**20
    batches, fio = {}, []
    with staging(args, "delete-simd-20261130", size) as image:
        status(args, "STAGING")
        staged_input(args, image, "delete", args.frozen / "delete-dense", args.frozen)
        for threads, order in ((8, ("scalar", "simd")), (16, ("simd", "scalar"))):
            for method, angle in METHODS:
                baseline = batches.setdefault(method, {}).setdefault(str(threads), {})
                for mode in order:
                    baseline[mode] = measure_delete(args, image, pristine, plan, method, angle, threads, mode)
                    write(args.output, "delete-results", batches)
        for jobs in (8, 16):
            for nominal in (32, 64, 128):
                fio.append(fio_read(args, image / "coordinates.pages", jobs, nominal // jobs, "total"))
                write(args.output, "fio-results", fio)
        for jobs in (8, 16):
            for depth in (32, 64, 128):
                fio.append(fio_read(args, image / "coordinates.pages", jobs, depth, "per-job"))
                write(args.output, "fio-results", fio)
    status(args, "SSD_COMPLETE")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("ssd", "quality"))
    for name in ("output", "inputs", "lock", "stage", "driver", "experiment"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    args.frozen = args.inputs / "measurements/pq-update-round5-20261129"
    try:
        if args.phase == "ssd":
            ssd(args)
        else:
            quality(args)
            write(args.output, "quality-status", dict(state="COMPLETE"))
    except Exception as error:
        write(args.output, args.phase + "-error", dict(state="STOPPED", error=str(error)))
        raise


if __name__ == "__main__":
    main()
