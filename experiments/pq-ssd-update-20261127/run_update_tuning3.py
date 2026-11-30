"""Small update replays and a DRAM-only interval refresh study on frozen Laion data."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np

from prepare_laion2m import N
from prepare_smoke import ALPHAS, digest, matrix, write_matrix
from run_delete_bottleneck import bindings, prepare, run_with_smt_guard
from run_delete_mixed_dram import METHODS
from run_delete_simd import next_attempt
from run_delete_tuning2 import replay as delete_replay
from run_laion2m_performance import check_layout, log_rows, records
from run_laion2m_pq_round2 import GRID, PMEM, bind, bracket, command, query_jobs, query_rows, stage_bytes, status
from run_laion2m_pq_round3 import MAX_INSERT_POINTS, settle_update
from run_laion2m_pq_round4 import staging
from run_laion2m_pq_round5 import PREP, metadata, repack, sample, staged_input, state_flags, validate_maps_for_checkpoint
from run_laion2m_pq_round6 import prepare_image
from run_smoke import execute, write


INSERT_FAST = ["--insert-simd-exact", "--insert-batch-writes"]
DELETE_BASE = ["--repair-batch-writes"]
DELETE_FAST = DELETE_BASE + ["--repair-parallel-plan"]
REFRESH_CORES = {0: (0, "0-15"), 3: (1, "24-39"), 5: (2, "48-63")}


def mode_flags(mode):
    return ["--deferred-backlinks", 1] if mode == "deferred" else []


def wait_for_marker(args, name):
    path = args.output / (name + ".json")
    while not path.is_file():
        if (args.output / "validate-error.json").is_file():
            raise RuntimeError("10K compatibility failed")
        time.sleep(5)


def small(args):
    root = args.output / "small"
    root.mkdir(exist_ok=True)
    marker = root / "validation.json"
    if marker.exists():
        return
    source = args.experiment / "delete-gate-aligned"
    roi = {}
    for method, angle in METHODS:
        for operation, mode in (("delete", "always"), ("insert", "always"), ("insert", "deferred")):
            if operation == "delete" and angle:
                continue
            name = f"{method}-{operation}-{mode}"
            variants = {}
            for label in ("before", "after"):
                work = root / (name + "-" + label)
                image, layout = prepare_image(source / "initial", work)
                raw, plan = work / "raw.jsonl", work / "plan.txt"
                center, dead = work / "center.sum", work / "deleted.u32"
                tags, pq = work / "tags.u64", work / "positions.u32"
                extra = []
                if operation == "delete":
                    plan.write_text(f"1 delete {source / 'delete.bin'} -\n", encoding="ascii")
                    extra = DELETE_FAST if label == "after" else DELETE_BASE
                    extra = [*extra, "--merge-threads", 8, "--report-delete-indegree", "--repair-stage-profile"]
                else:
                    data = []
                    for axis in ("x", "y"):
                        dest = work / (axis + ".bin")
                        write_matrix(dest, matrix(args.inputs / f"insert-{axis}.bin", "<f4")[:1000])
                        data.append(dest)
                    plan.write_text(f"1 insert {data[0]} {data[1]}\n", encoding="ascii")
                    extra = ["--insert-threads", 1, *mode_flags(mode)]
                    if mode == "deferred":
                        # Inline refresh and the explicit phase at the same checkpoint.
                        if label == "before":
                            extra += ["--refresh-every", 1, "--refresh-min-stale", 1]
                        else:
                            with plan.open("a") as stream:
                                stream.write("1 refresh 1 -\n")
                    if label == "after":
                        extra += INSERT_FAST
                opts = layout + extra + ["--center-out", center, "--deleted-out", dead,
                                          "--tags-out", tags, "--pq-map-out", pq, "--report-entry-set"]
                artifacts = [image / f for f in ("graph.pages", "coordinates.pages", "pq.pages")]
                artifacts += [Path(str(raw) + ".meta"), center, dead, tags, pq]
                if mode == "deferred":
                    stale = work / "stale.u64"
                    opts += ["--stale-out", stale]
                    artifacts.append(stale)
                execute(work / "run.log", PREP + command(args, image, plan, raw, opts, angle, device=PMEM), os.environ)
                rows = log_rows(raw)
                op = next(r for r in rows if r["phase"] == operation)
                audit = next(r for r in rows if r["phase"] == "audit")
                if operation == "insert" and audit["new_zero_indegree"]:
                    raise RuntimeError("10K insertion failed structural gate")
                variants[label] = dict(files={f.name: digest(f) for f in artifacts}, update=op,
                                       refresh=next((r for r in rows if r["phase"] == "refresh"), None))
            if variants["before"]["files"] != variants["after"]["files"]:
                raise RuntimeError(name + " 10K end state is not byte-identical")
            if operation == "insert" and variants["after"]["update"]["write_batches"] >= variants["before"]["update"]["write_batches"]:
                raise RuntimeError(name + " did not exercise parallel direct writes")
            roi[name] = variants
    write(root, "validation", roi)


def run_delete(args):
    plan = prepare(args)
    source = check_layout(args.inputs, "delete", "off") / "graph.pages"
    args.graph_hash = digest(source)
    results = {}
    with staging(args, "tuning3-delete", stage_bytes(args, N) + 256 * 2**20) as image:
        status(args, "STAGING_DELETE")
        staged_input(args, image, "delete", args.frozen / "delete-dense", args.frozen)
        for threads in (8, 16, 24):
            case = results.setdefault(str(threads), {})
            for name, flags in (("current", DELETE_BASE), ("parallel-plan", DELETE_FAST)):
                case[name] = delete_replay(args, image, source, plan, "deg", 0, threads, name, flags)
                if case[name]["graph_sha256"] != case["current"]["graph_sha256"]:
                    raise RuntimeError("optimized delete changed output topology")
                write(args.output, "delete-results", results)


def insert_inputs(args, root, count=2000):
    vectors = [root / f"insert-{axis}.bin" for axis in ("x", "y")]
    for axis, path in enumerate(vectors):
        source = sample(args.frozen, "insert", 1, axis)
        initial = matrix(source, "<f4")[:count]
        alternate = matrix(args.inputs / ("insert-" + ("x" if axis == 0 else "y") + ".bin"), "<f4")[:count]
        if not np.array_equal(initial, alternate):
            raise RuntimeError("insertion prefix differs from frozen trajectory")
        write_matrix(path, initial)
    plan = root / "insert.txt"
    plan.write_text(f"1 insert {vectors[0]} {vectors[1]}\n", encoding="ascii")
    return plan


def run_insert(args):
    plan = insert_inputs(args, args.output)
    baseline = check_layout(args.inputs, "insert", "off") / "graph.pages"
    valid_size = N // 2
    if valid_size % 32:
        raise RuntimeError("insertion staging reset needs page-aligned coordinate and PQ extent")
    results = {}
    with staging(args, "tuning3-insert", stage_bytes(args, valid_size + 2000) + 256 * 2**20) as image:
        status(args, "STAGING_INSERT")
        staged_input(args, image, "insert", args.frozen / "insert-dense", args.frozen)
        extents = {f: ((image / f).stat().st_size, digest(image / f)) for f in ("coordinates.pages", "pq.pages")}
        for threads in (8, 16):
            for method, angle in METHODS:
                for mode in ("always", "deferred"):
                    arms = results.setdefault(method, {}).setdefault(str(threads), {}).setdefault(mode, {})
                    order = ("before", "after") if threads == 8 else ("after", "before")
                    for variant in order:
                        label = f"insert-{method}-{threads}-{mode}-{variant}"
                        saved = args.output / (label + "-result.json")
                        while not saved.is_file():
                            attempt = next_attempt(args.output, label, ".log")
                            for f, (extent, identity) in extents.items():
                                path = image / f
                                os.truncate(path, extent)
                                if digest(path) != identity:
                                    raise RuntimeError(f"insertion changed initial extent of {f}")
                            shutil.copyfile(baseline, image / "graph.pages")
                            suffix = INSERT_FAST if variant == "after" else []
                            opts = state_flags(image) + ["--l-ins", 100, "--max-points", valid_size + 2000,
                                     "--detail-profile", "--insert-threads", threads, *mode_flags(mode), *suffix]
                            raw = args.output / (attempt + ".jsonl")
                            settle_update(args, image, attempt)
                            cpus, siblings = bindings(threads)
                            argv = bind(f"72-{71+threads}", 3) + command(args, image, plan, raw, opts, angle)
                            if run_with_smt_guard(args, attempt, argv, cpus, siblings) > .10:
                                continue
                            updates, audits = records(raw, "insert", 2000, 1)
                            r = updates[0]
                            if (r["insert_threads"] != threads or bool(r["insert_simd_exact"]) != (variant == "after")
                                    or bool(r["insert_batch_writes"]) != (variant == "after")):
                                raise RuntimeError("insertion run uses wrong configuration")
                            write(args.output, label + "-result", dict(update=r, audit=audits[0], case=attempt))
                        arms[variant] = json.loads(saved.read_text())
                        write(args.output, "insert-results", results)


def refresh_snapshot(args, source, stem, lines, cpu, threshold=0):
    root = args.output / "sim"
    target = root / (stem + "-index")
    summary = root / (stem + "-summary.json")
    if summary.is_file() and (target / "index.meta").is_file():
        copy_codebooks(source, target)
        return target, json.loads(summary.read_text())
    raw, plan = (root / (stem + suffix) for suffix in (".jsonl", ".txt"))
    plan.write_text("".join(lines), encoding="ascii")
    # Export topology/coordinates/PQ in memory and write the separate sidecars
    # in a sibling directory until the C++ exporter has made the snapshot.
    side = root / (stem + "-sidecar")
    side.mkdir(exist_ok=True)
    opts = state_flags(source) + mode_flags("deferred") + INSERT_FAST
    if (source / "stale.u64").is_file():
        opts += ["--stale-in", source / "stale.u64"]
    opts += ["--l-ins", 100, "--insert-threads", args.sim_threads, "--max-points", MAX_INSERT_POINTS,
             "--dram-export", target, "--center-out", side / "center.sum", "--stale-out", side / "stale.u64",
             "--tags-out", side / "tags.u64", "--deleted-out", side / "deleted.u32",
             "--pq-map-out", side / "positions.u32"]
    write(root, stem + "-status", {"state": "RUNNING", "raw": str(raw), "threshold": threshold, "numa": cpu[0]})
    execute(root / (stem + ".log"), ["nice", "-n", 10] + bind(cpu[1], cpu[0]) +
            command(args, source, plan, raw, opts, 10, device=PMEM), os.environ)
    for f in side.iterdir():
        f.replace(target / f.name)
    copy_codebooks(source, target)
    validate_maps_for_checkpoint(target)
    rows = log_rows(raw)
    if any(r["phase"] in ("audit", "refresh") and r["new_zero_indegree"] for r in rows):
        raise RuntimeError(f"structural gate failed for {stem}")
    result = dict(audits=[r for r in rows if r["phase"] == "audit"],
                  refresh=[r for r in rows if r["phase"] == "refresh"])
    write(root, stem + "-summary", result)
    return target, result


def copy_codebooks(source, target):
    for name in ("emb_pq_pivots.bin", "loc_pq_pivots.bin", "centers.bin"):
        if not (target / name).is_file():
            shutil.copyfile(source / name, target / name)


def sim_insert_lines(args, first, last):
    identity = json.loads((args.frozen / "inputs.json").read_text())
    result = []
    for b in range(first, last + 1):
        x, y = (sample(args.frozen, "insert", b, f) for f in (0, 1))
        for path in (x, y):
            if digest(path) != identity[path.name]:
                raise RuntimeError("refresh simulation insertion trace changed")
        result.append(f"{b} insert {x} {y}\n")
    return result


def pq_query(args, image, label, cpu):
    root = args.output / "sim"
    report = args.inputs / "ground-truth/insert-200000"
    grid = {str(alpha): [int(L) for L in GRID if L >= metadata(image)[3]] for alpha in ALPHAS}
    plan = root / (label + "-queries.txt")
    query_jobs(plan, report, grid)
    raw = root / (label + "-queries.jsonl")
    opts = state_flags(image) + ["--dram", "--query-threads", args.sim_threads]
    execute(root / (label + "-queries.log"), ["nice", "-n", 10] + bind(cpu[1], cpu[0]) +
            command(args, image, plan, raw, opts, 10, device=PMEM), os.environ)
    rows = query_rows(raw, grid)
    result = {}
    for alpha, depths in grid.items():
        hit = bracket([rows[alpha, L] for L in depths])
        if hit is None:
            raise RuntimeError(f"95% recall not bracketed for {label} alpha={alpha}")
        lo, hi, fraction = hit
        pages = [r["pq_read_pages"] / r["queries"] for r in (lo, hi)]
        result[alpha] = dict(pq_pages=pages[0] * (1 - fraction) + pages[1] * fraction,
                             low=lo["L"], high=hi["L"], low_recall=lo["recall"], high_recall=hi["recall"])
    return result


def simulate(args):
    root = args.output / "sim"
    root.mkdir(exist_ok=True)
    wait_for_marker(args, "validated")
    initial = root / "initial"
    if not (initial / "center.sum").is_file():
        staged_input(args, initial, "insert", args.frozen / "insert-dense", args.frozen)
    prefix = sim_insert_lines(args, 1, 5)
    suffix = sim_insert_lines(args, 6, 10)
    shared, shared_summary = refresh_snapshot(args, initial, "common5", prefix, REFRESH_CORES[5])
    if len(shared_summary["audits"]) != 5:
        raise RuntimeError("shared prefix incomplete")

    def arm(threshold):
        cpu = REFRESH_CORES[threshold]
        label = f"threshold-{threshold}"
        if threshold:
            first, at5 = refresh_snapshot(args, shared, label + "-5", [f"5 refresh {threshold} -\n"], cpu, threshold)
        else:
            first = root / (label + "-5-index")
            if not first.is_dir():
                shutil.copytree(shared, first)
            copy_codebooks(shared, first)
            at5 = dict(refresh=[])
        # Use the fifth-round dense BFS repack schedule. Keep its artifact
        # directory private to each arm while three DRAM arms run independently.
        private = argparse.Namespace(**vars(args))
        private.output = root / (label + "-repack")
        private.output.mkdir(exist_ok=True)
        for image, batch in ((first, 5),):
            if not (private.output / f"done-{batch}.json").is_file():
                write(private.output, f"done-{batch}", repack(private, image, False, label, batch))
        lines = suffix + ([f"10 refresh {threshold} -\n"] if threshold else [])
        final, at10 = refresh_snapshot(args, first, label + "-10", lines, cpu, threshold)
        if not (private.output / "done-10.json").is_file():
            write(private.output, "done-10", repack(private, final, False, label, 10))
        expected = int(bool(threshold))
        if len(at10["audits"]) != 5 or len(at5["refresh"]) != expected or len(at10["refresh"]) != expected:
            raise RuntimeError(f"{label} refresh cadence differs")
        return dict(refresh5=at5["refresh"], refresh10=at10["refresh"], audits=at10["audits"],
                    metrics=pq_query(args, final, label, cpu))

    always = args.frozen / "final-insert-active"
    with ThreadPoolExecutor(max_workers=3) as pool:
        work = {t: pool.submit(arm, t) for t in (3, 5, 0)}
        baseline = pq_query(args, always, "round5-always", REFRESH_CORES[5])
        cases = {}
        for t, future in work.items():
            cases[str(t)] = future.result()
            write(root, "partial", dict(baseline=baseline, cases=cases))
    write(root, "results", dict(baseline=baseline, cases=cases, threads=args.sim_threads))
    write(args.output, "simulation-status", dict(state="COMPLETE"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("validate", "ssd", "simulate"))
    for k in ("output", "inputs", "lock", "stage", "driver", "experiment"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--sim-threads", type=int, choices=(8, 16), default=8)
    args = parser.parse_args()
    args.frozen = args.inputs / "measurements/pq-update-round5-20261129"
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        if args.phase == "validate":
            small(args)
            write(args.output, "validated", dict(state="COMPLETE"))
        elif args.phase == "ssd":
            wait_for_marker(args, "validated")
            run_delete(args)
            run_insert(args)
            status(args, "SSD_COMPLETE")
        else:
            simulate(args)
    except Exception as error:
        write(args.output, args.phase + "-error", dict(state="STOPPED", error=str(error)))
        raise


if __name__ == "__main__":
    main()
