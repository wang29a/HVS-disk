"""Validate ordered deletion batching and evaluate ADC-assisted expansion."""

import argparse
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np

from prepare_laion2m import N
from prepare_smoke import digest, matrix, write_matrix
from run_delete_bottleneck import bindings, prepare, run_with_smt_guard
from run_delete_mixed_dram import LIMITED, METHODS
from run_delete_simd import next_attempt, read_block_stats
from run_laion2m_performance import check_layout, log_rows, records
from run_laion2m_pq_round2 import PMEM, bind, command, stage_bytes, status
from run_laion2m_pq_round3 import settle_update
from run_laion2m_pq_round4 import staging
from run_laion2m_pq_round5 import PREP, staged_input, state_flags
from run_laion2m_pq_round6 import exact_metrics, prepare_image
from run_matched_gate import read_port_layout
from run_smoke import execute, write


PART1 = ["--repair-batch-writes", "--repair-entry-reuse"]
PART2 = PART1 + ["--repair-batch-reads"]
ADC = PART2 + ["--repair-expand-adc"]
FILES = ("topology", "coordinates", "pq")


def flags(method, threads, options=()):
    return ["--merge-threads", threads, "--report-delete-indegree", "--report-entry-set", "--repair-stage-profile",
            *(LIMITED if method == "active" else ()), *options]


def small(args):
    root = args.output / "small"
    root.mkdir(exist_ok=True)
    marker = root / "validation.json"
    if marker.is_file():
        return
    case = args.experiment / "delete-gate-aligned"
    parts = np.split(matrix(case / "delete.bin", "<u4"), 2)
    lines = []
    for number, ids in enumerate(parts, 1):
        sample = root / f"delete-{number}.bin"
        write_matrix(sample, ids)
        lines.append(f"{number} delete {sample} -\n")
    plan = root / "delete.txt"
    plan.write_text("".join(lines), encoding="ascii")
    result = {}
    for method, angle in METHODS:
        controls = {}
        for label, extra in (("baseline", ()), ("optimized", PART2)):
            work = root / (method + "-" + label)
            image, layout = prepare_image(case / "initial", work)
            raw = work / "raw.jsonl"
            center, dead = work / "center.sum", work / "deleted.u32"
            opts = flags(method, 8, extra) + ["--center-out", center, "--deleted-out", dead]
            execute(work / "run.log", PREP + command(args, image, plan, raw, layout + opts, angle, device=PMEM), os.environ)
            updates, audits = records(raw, "delete", len(parts[0]), 2)
            controls[label] = dict(files={f.name: digest(f) for f in (image / "graph.pages", Path(str(raw) + ".meta"),
                                                                     center, dead)}, audits=audits, updates=updates)
        x, y = controls["baseline"], controls["optimized"]
        if x["files"] != y["files"] or x["audits"] != y["audits"]:
            raise RuntimeError(f"10K equivalence failed for {method}")
        if max(u["repair_write_max"] for u in y["updates"]) <= 1:
            raise RuntimeError("10K did not exercise multi-page write")
        if method == "active" and not all(u["entry_score_reused"] == u["repair_nodes"] for u in y["updates"]):
            raise RuntimeError("10K did not reuse all repaired entry scores")
        result[method] = controls
    write(root, "validation", result)


def quality(args):
    root = args.output / "quality"
    root.mkdir(exist_ok=True)
    marker = root / "quality.json"
    if marker.is_file():
        return json.loads(marker.read_text())
    frozen = args.inputs / "measurements/pq-update-round8-20261129/quality-fixture"
    known = args.inputs / "measurements/delete-simd-20261130/quality"
    nav = args.experiment / "followup-aligned"
    live = np.load(frozen / "live.npy")
    ids = matrix(frozen / "delete.bin", "<u4").ravel()
    remap = {int(v): i for i, v in enumerate(live)}
    if len(live) != 99000 or len(ids) != 1000:
        raise RuntimeError("invalid 100K quality fixture")
    plan = root / "delete.txt"
    plan.write_text(f"1 delete {frozen / 'delete.bin'} -\n", encoding="ascii")
    reference = json.loads((known / "quality.json").read_text())["active"]["simd"]
    work = root / "active-adc"
    image, layout = prepare_image(nav / "g2-full", work)
    final = work / "final"
    raw = work / "raw.jsonl"
    opts = flags("active", 8, ADC) + ["--dram-export", final]
    execute(work / "run.log", PREP + command(args, image, plan, raw, layout + opts, 10, device=PMEM), os.environ)
    updates, audits = records(raw, "delete", len(ids), 1)
    entries, graph = read_port_layout(final)
    if any(i not in remap for i in entries) or any(graph[i] for i in ids):
        raise RuntimeError("100K ADC quality graph contains deleted entry or row")
    compact = ([remap[e] for e in entries], [{remap[v]: ranges for v, ranges in graph[i].items()} for i in live])
    metrics = exact_metrics(args, work, frozen / "coordinates.pages", compact, nav / "g2-report", truth=frozen)
    changes = {}
    for alpha, baseline in reference["metrics"].items():
        a, b = baseline["expanded"], metrics[alpha]["expanded"]
        if a is None or b is None:
            raise RuntimeError("95% ID recall outside tested L range")
        changes[alpha] = b / a - 1
    result = dict(passes=all(v <= .05 for v in changes.values()), changes=changes, baseline=reference,
                  simd_adc=dict(metrics=metrics, audit=audits[0], update=updates[0]))
    write(root, "quality", result)
    return result


def estimate(args):
    root = args.output / "estimate"
    root.mkdir(exist_ok=True)
    result = {}
    image = args.inputs / "measurements/delete-locality-20261129/fixture"
    identity = json.loads((image.parent / "trace-identity.json").read_text())["inputs"]
    for name in ("graph.pages", "positions.u32"):
        if digest(image / name) != identity[name]:
            raise RuntimeError("DRAM 2M source identity differs")
    # The 2M simulator opens the frozen input read-only in DRAM mode.
    plan = args.output / "delete.txt"
    for label, extra in (("current", ()), ("batch-reads", PART2), ("adc", ADC)):
        out = root / (label + ".jsonl")
        if not Path(str(out) + ".meta").is_file():
            opts = state_flags(image) + flags("active", 8, extra) + ["--dram"]
            execute(root / (label + ".log"), PREP + command(args, image, plan, out, opts, 10, device=PMEM), os.environ)
        updates, audits = records(out, "delete", 2000, 1)
        r = updates[0]
        if r["repair_nodes"] != 55907 or not r["repair_tier_nodes"][2]:
            raise RuntimeError("incorrect 2M modeled request population")
        result[label] = dict(update=r, audit=audits[0])
    write(root, "requests", result)


def replay(args, image, pristine, plan, method, angle, threads, name, extra):
    case = f"{method}-{threads}-{name}"
    saved = args.output / (case + "-result.json")
    if saved.is_file():
        return json.loads(saved.read_text())
    physical, siblings = bindings(threads)
    path = image / "graph.pages"
    while True:
        label = next_attempt(args.output, case, ".log")
        raw = args.output / (label + ".jsonl")
        shutil.copyfile(pristine, path)
        if digest(path) != args.graph_hash:
            raise RuntimeError("NVMe3 copy differs from frozen initial topology")
        settle_update(args, image, label)
        argv = bind(f"72-{71 + threads}", 3) + command(args, image, plan, raw,
                                                       state_flags(image) + flags(method, threads, extra), angle)
        if run_with_smt_guard(args, label, argv, physical, siblings) > .10:
            continue
        updates, audits = records(raw, "delete", 2000, 1)
        r = updates[0]
        if not r["repair_simd_exact"] or r["merge_threads"] != threads or r["repair_nodes"] != 55907:
            raise RuntimeError("unexpected configuration or affected rows")
        result = dict(raw=r, audit=audits[0], graph_sha256=digest(path), label=label)
        write(args.output, case + "-result", result)
        return result


def fio_case(args, image, fractions, jobs, offered):
    name = f"fio-mixed-j{jobs}-r{offered}"
    cache = args.output / (name + "-result.json")
    if cache.is_file():
        return json.loads(cache.read_text())
    # Reserve one topology job and allocate the rest to coordinates and PQ.
    topology_jobs = max(1, round(jobs * fractions["topology"]))
    pq_jobs = min(jobs - topology_jobs - 1, max(1, round(jobs * fractions["pq"])))
    counts = {"topology": topology_jobs, "pq": pq_jobs, "coordinates": jobs - topology_jobs - pq_jobs}
    physical, siblings = bindings(jobs)
    settings = ["[global]", "ioengine=libaio", "rw=randread", "direct=1", "invalidate=0",
                "allow_file_create=0", "thread=1", "norandommap=1", "randrepeat=1",
                "time_based=1", "runtime=12", "ramp_time=3", "iodepth=" + str(64 // jobs)]
    first = 72
    for file in FILES:
        path = image / ({ "topology": "graph.pages", "coordinates": "coordinates.pages", "pq": "pq.pages" }[file])
        lanes = counts[file]
        settings.extend(["", f"[{file}]", "filename=" + str(path), "size=" + str(path.stat().st_size),
                         "bs=" + ("4k" if file == "pq" else "8k"), "numjobs=" + str(lanes),
                         "cpus_allowed_policy=split", f"cpus_allowed={first}-{first + lanes - 1}",
                         "rate_iops=" + str(round(offered * fractions[file] / lanes))])
        first += lanes
    while True:
        label = next_attempt(args.output, name, ".log")
        jobfile = args.output / (label + ".fio")
        jobfile.write_text("\n".join(settings) + "\n", encoding="ascii")
        raw = args.output / (label + ".json")
        argv = bind(f"72-{71 + jobs}", 3) + ["fio", "--readonly", "--output-format=json", "--output=" + str(raw), jobfile]
        stamps = []
        def sample():
            stamps.append((time.monotonic(), read_block_stats()))
        if run_with_smt_guard(args, label, argv, physical, siblings, measurement_hook=sample) > .10:
            continue
        rates = dict.fromkeys(FILES, 0.0)
        for task in json.loads(raw.read_text())["jobs"]:
            if task["error"] or task["write"]["io_bytes"] or task["trim"]["io_bytes"]:
                raise RuntimeError("invalid read-only fio outcome")
            rates[task["jobname"]] += task["read"]["iops"]
        actual = sum(rates.values())
        (start, prior), (end, end_counts) = stamps
        result = dict(label=label, jobs=jobs, offered=offered, iops=rates, total_iops=actual,
                      fractions={f: rates[f] / actual for f in FILES}, target=fractions,
                      device_qd=(end_counts[10] - prior[10]) / (1000 * (end - start)))
        write(args.output, name + "-result", result)
        return result


def wait_for_validation(args):
    root = args.output
    while True:
        error = root / "validate-error.json"
        if error.is_file():
            raise RuntimeError("validation failed: " + str(error))
        ready = root / "validated.json"
        if ready.is_file():
            return json.loads(ready.read_text())
        status(args, "WAITING_FOR_10K")
        time.sleep(5)


def ssd(args):
    plan = prepare(args)
    wait_for_validation(args)
    prior = args.inputs / "measurements/delete-simd-20261130/delete-results.json"
    reference = json.loads(prior.read_text())
    x = reference["active"]["8"]["simd"]["raw"]
    measured = {file: x[file + "_read_pages"] for file in FILES}
    fractions = {f: v / sum(measured.values()) for f, v in measured.items()}
    source = check_layout(args.inputs, "delete", "off") / "graph.pages"
    args.graph_hash = digest(source)
    cases, fio = {}, []
    with staging(args, "delete-tuning2", stage_bytes(args, N) + 256 * 2**20) as image:
        status(args, "STAGING")
        staged_input(args, image, "delete", args.frozen / "delete-dense", args.frozen)
        for jobs in (8, 16):
            for offered in (200000, 280000, 320000, 370000):
                fio.append(fio_case(args, image, fractions, jobs, offered))
                write(args.output, "fio-mixed", fio)
        for threads in (8, 16):
            for method, angle in METHODS:
                arms = cases.setdefault(method, {}).setdefault(str(threads), {})
                order = [("current", ()), ("serial", PART1)]
                if method == "active":
                    order += [("batched-reads", PART2)]
                for name, extra in order:
                    arms[name] = replay(args, image, source, plan, method, angle, threads, name, extra)
                    if arms[name]["graph_sha256"] != arms["current"]["graph_sha256"]:
                        raise RuntimeError(f"non-ADC final graph differs in {method} {threads} {name}")
                    write(args.output, "replays", cases)
        marker = args.output / "quality/quality.json"
        while not marker.is_file():
            if (args.output / "validate-error.json").is_file():
                raise RuntimeError("ADC quality run failed")
            status(args, "WAITING_FOR_ADC_QUALITY")
            time.sleep(5)
        if json.loads(marker.read_text())["passes"]:
            for threads in (8, 16):
                arms = cases["active"][str(threads)]
                arms["adc"] = replay(args, image, source, plan, "active", 10, threads, "adc", ADC)
                write(args.output, "replays", cases)
    status(args, "SSD_COMPLETE")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("validate", "ssd"))
    for field in ("output", "inputs", "lock", "stage", "driver", "experiment"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    args.frozen = args.inputs / "measurements/pq-update-round5-20261129"
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        if args.phase == "ssd":
            ssd(args)
        else:
            small(args)
            write(args.output, "validated", {"state": "10K_COMPLETE"})
            quality(args)
            while not (args.output / "delete.txt").is_file():
                time.sleep(2)
            estimate(args)
            write(args.output, "validate-status", {"state": "COMPLETE"})
    except Exception as error:
        write(args.output, args.phase + "-error", dict(state="STOPPED", error=str(error)))
        raise


if __name__ == "__main__":
    main()
