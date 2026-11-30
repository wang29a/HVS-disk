"""Freeze and run the Laion 2M main/ablation matrix and paired SSD queries."""

import argparse
import json
import mmap
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

import numpy as np

from prepare_laion2m import N
from prepare_smoke import ALPHAS, digest, matrix, write_matrix
from run_delete_bottleneck import bindings, run_with_smt_guard
from run_delete_simd import next_attempt, read_block_stats
from run_followup_gates import progress
from run_laion2m_performance import log_rows
from run_laion2m_pq_round2 import GRID, PMEM, bind, bracket, command, query_jobs, query_rows, stage_bytes, status
from run_laion2m_pq_round3 import protected_layout, settle_update
from run_laion2m_pq_round4 import staging
from run_laion2m_pq_round5 import metadata, query_line, sample, staged_input, state_flags, validate_maps_for_checkpoint
from run_laion2m_pq_round6 import prepare_image
from run_smoke import execute, write


BATCH = 20000
CPU = bind("72-79", 3)
PREP = ["nice", "-n", 10] + bind("56-63", 2)
COMMON = ["--uniform-update-simd", "--l-ins", 100, "--insert-threads", 8,
          "--merge-threads", 8, "--query-threads", 8, "--report-delete-indegree",
          "--report-insert-unreachable", "--report-entry-set", "--detail-profile", "--repair-stage-profile"]
MAIN = [(f"{group}-{op}", op, group, "", 10) for group in ("G1", "G2", "G3") for op in ("insert", "delete")]
ABLATIONS = [(f"insert-{drop}", "insert", "G3", drop, 2 if drop == "serial-write" else 10)
             for drop in ("always-prune", "no-refresh", "no-repack", "serial-write")]
ABLATIONS += [(f"delete-{drop}", "delete", "G3", drop, 2)
              for drop in ("no-shortlist", "serial-expand", "entry-reread", "serial-write")]
CHECKLIST = "六组主对照 → 末图三轮配对 → 四项插入消融 → 四项删除消融 → 三项十批插入消融末图配对 → 总报告。"


def policy(op, group, drop, with_refresh=True):
    options = list(COMMON)
    if group != "G3":
        return options
    if op == "insert":
        if drop != "always-prune":
            options += ["--deferred-backlinks", 1]
            if drop != "no-refresh" and with_refresh:
                options += ["--refresh-every", 5, "--refresh-min-stale", 3]
        if drop != "serial-write":
            options.append("--insert-batch-writes")
    else:
        if drop != "no-shortlist":
            options += ["--delete-prefilter", 40, "--expanded-only-prefilter"]
        if drop != "serial-expand":
            options.append("--repair-batch-reads")
        if drop != "entry-reread":
            options.append("--repair-entry-reuse")
        if drop != "serial-write":
            options.append("--repair-batch-writes")
    return options


def measured(args, image, plan, name, options, angle, seconds=0):
    stable = args.output / (name + "-accepted.json")
    if stable.is_file():
        raise RuntimeError("cannot re-use an old measurement on a mutable working image: " + name)
    cores, siblings = bindings(8)
    while True:
        label = next_attempt(args.output, name, ".log")
        raw = args.output / (label + ".jsonl")
        query = name.startswith(("static-", "check-"))
        def update_interval():
            row = log_rows(raw)[0]
            return row["update_start_ns"] / 1e9, row["update_end_ns"] / 1e9
        peak = run_with_smt_guard(args, label, CPU + command(args, image, plan, raw, options, angle, seconds),
                                  cores, siblings, timed_interval=None if query else update_interval)
        if peak <= .10:
            write(args.output, name + "-accepted", dict(raw=raw.name, sibling_peak=peak))
            return raw
        if not query:
            raise InterruptedError("SMT interference in " + label)


def direct_copy(src, dst, direct_src=False, direct_dst=False):
    length = src.stat().st_size
    block = 2**20
    if not length or length % 4096:
        raise RuntimeError("direct copy requires a positive page-aligned file")
    rd = os.open(str(src), os.O_RDONLY | (os.O_DIRECT if direct_src else 0))
    try:
        wd = os.open(str(dst), os.O_CREAT | os.O_EXCL | os.O_WRONLY | (os.O_DIRECT if direct_dst else 0), 0o600)
        try:
            with mmap.mmap(-1, block) as buffer:
                view = memoryview(buffer)
                try:
                    left = length
                    while left:
                        size = min(block, left)
                        if os.readv(rd, [view[:size]]) != size or os.write(wd, view[:size]) != size:
                            raise IOError("short aligned copy")
                        left -= size
                finally:
                    view.release()
            os.fsync(wd)
        finally:
            os.close(wd)
    finally:
        os.close(rd)
    return length


def repack(args, image, name, batch):
    status(args, "REPACKING", case=name, batch=batch)
    affinity = os.sched_getaffinity(0)
    os.sched_setaffinity(0, set(bindings(8)[0]))
    try:
        return repack_on_numa3(args, image, name, batch)
    finally:
        os.sched_setaffinity(0, affinity)


def repack_on_numa3(args, image, name, batch):
    before = read_block_stats()
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="repack-", dir=str(args.output)) as folder:
        scratch = Path(folder)
        topo = direct_copy(image / "graph.pages", scratch / "graph.pages", direct_src=True)
        pq = direct_copy(image / "pq.pages", scratch / "pq.pages", direct_src=True)
        for f in ("index.meta", "positions.u32"):
            shutil.copyfile(image / f, scratch / f)
        dest = scratch / "repacked"
        protected_layout(scratch, scratch / "pq.pages", dest, old_map=scratch / "positions.u32", page_slots=32)
        stamp = json.loads((dest / "identity.json").read_text())
        written = direct_copy(dest / "pq.pages", image / "pq.tmp", direct_dst=True)
        os.replace(str(image / "pq.tmp"), str(image / "pq.pages"))
        shutil.copyfile(dest / "positions.u32", image / "positions.tmp")
        os.replace(str(image / "positions.tmp"), str(image / "positions.u32"))
    elapsed = time.monotonic() - started
    after = read_block_stats()
    validate_maps_for_checkpoint(image)
    if digest(image / "pq.pages") != stamp["reordered_pq_sha256"]:
        raise RuntimeError("repacked PQ persisted bytes differ")
    ret = dict(batch=batch, seconds=elapsed, topology_read_pages=topo//8192, pq_read_pages=pq//4096,
               pq_write_pages=written//4096, device_reads=after[0]-before[0], device_writes=after[4]-before[4],
               identity=stamp)
    write(args.output, f"{name}-repack-{batch:02d}", ret)
    return ret


def output_options(image, sidecars, deferred):
    flags = state_flags(image)
    if (image / "stale.u64").is_file():
        flags += ["--stale-in", image / "stale.u64"]
    flags += ["--center-out", sidecars / "center.sum", "--pq-map-out", sidecars / "positions.u32",
              "--tags-out", sidecars / "tags.u64", "--deleted-out", sidecars / "deleted.u32"]
    if deferred:
        flags += ["--stale-out", sidecars / "stale.u64"]
    return flags


def publish_snapshot(raw, image, sidecars):
    shutil.copyfile(Path(str(raw) + ".meta"), image / "index.meta")
    for path in sidecars.iterdir():
        os.replace(str(path), str(image / path.name))
    validate_maps_for_checkpoint(image)


def archived_image(args, case):
    return (args.output if case.startswith("G") else args.ablations_archive) / ("final-" + case)


def archive(args, name, image, op):
    final = archived_image(args, name)
    pending = final.with_name(final.name + ".copying")
    if final.exists() or pending.exists():
        raise RuntimeError("archive destination already exists: " + str(final))
    pending.mkdir(parents=True)
    identity = {}
    for src in sorted(image.iterdir()):
        if not src.is_file():
            raise RuntimeError("unexpected staging directory during archive")
        target = pending / src.name
        sha = digest(src)
        # The delete executor leaves coordinates byte-identical to the
        # immutable dataset. Keep an independently checked read-only link.
        frozen = args.inputs / "shared/xy.pages"
        if op == "delete" and src.name == "coordinates.pages" and src.stat().st_size == frozen.stat().st_size:
            if sha != args.coordinates_hash:
                raise RuntimeError("deletion altered the frozen coordinate file")
            os.link(str(frozen), str(target))
        else:
            shutil.copyfile(src, target)
        if digest(target) != sha:
            raise RuntimeError("archive copy identity differs: " + src.name)
        identity[src.name] = dict(sha256=sha, bytes=src.stat().st_size)
    pending.rename(final)
    return identity


def validate_cohort(path, full):
    x, y = (matrix(path / (axis + ".bin"), "<f4") for axis in ("x", "y"))
    if x.shape != y.shape or x.shape[1] != 512 or not len(x):
        raise RuntimeError("query cohort dimensions differ: " + str(path))
    weights = ALPHAS if full else [0.5]
    for alpha in weights:
        if matrix(path / f"gt-{alpha}.bin", "<u4").shape != (len(x), 10):
            raise RuntimeError("truth dimensions differ: " + str(path))
    return {p.name: digest(p) for p in sorted(path.glob("*.bin"))}


def preflight(args):
    root = args.output
    raw = json.loads((args.frozen / "inputs.json").read_text())
    samples, truth = {}, {}
    for op in ("insert", "delete"):
        for i in range(1, 11):
            for dim in range(2 if op == "insert" else 1):
                f = sample(args.frozen, op, i, dim)
                sha = digest(f)
                if sha != raw[f.name]:
                    raise RuntimeError("frozen trajectory fingerprint fails: " + str(f))
                samples[f.name] = sha
            label = f"{op}-{i*BATCH:06d}"
            truth[label] = validate_cohort(args.inputs / "ground-truth" / label, i == 10)
        label = op + "-200000"
        truth["tune-" + label] = validate_cohort(args.inputs / "tune-truth" / label, True)
    args.coordinates_hash = digest(args.inputs / "shared/xy.pages")
    if args.coordinates_hash != raw["seed-delete.sum"]["coordinates_sha256"]:
        raise RuntimeError("shared delete coordinates differ from frozen manifest")
    common = dict(matrix=MAIN+ABLATIONS, samples=samples, truth=truth, driver_sha256=digest(args.driver),
                  deletion_coordinates=args.coordinates_hash, cores=bindings(8))
    old = root / "manifest.json"
    if old.exists() and json.loads(old.read_text()) != json.loads(json.dumps(common)):
        raise RuntimeError("formal matrix inputs changed since the original launch")
    write(root, "manifest", common)


def small(args):
    root = args.output / "preflight"
    marker = root / "small.json"
    if marker.is_file():
        return
    source = args.experiment / "delete-gate-aligned"
    result = {}
    for name, op, group, drop, _ in (MAIN + ABLATIONS):
        work = root / name
        image, layout = prepare_image(source / "initial", work)
        plan, raw = work / "update.txt", work / "update.jsonl"
        if op == "insert":
            paths = []
            for d in range(2):
                path = work / f"insert-{d}.bin"
                write_matrix(path, matrix(sample(args.frozen, "insert", 1, d), "<f4")[:100])
                paths.append(path)
            plan.write_text(f"5 insert {paths[0]} {paths[1]}\n", encoding="ascii")
        else:
            plan.write_text(f"1 delete {source / 'delete.bin'} -\n", encoding="ascii")
        angle = 0 if group == "G1" else 10
        execute(work / "update.log", PREP + command(args, image, plan, raw, layout+policy(op, group, drop),
                                                   angle, device=PMEM), os.environ)
        rows = log_rows(raw)
        a = next(r for r in rows if r["phase"] == "audit")
        r = next(r for r in rows if r["phase"] == op)
        if not r["uniform_update_simd"] or "unreachable_live" not in a or (op == "insert" and a["new_zero_indegree"]):
            raise RuntimeError("formal configuration/audit gate failed at " + name)
        result[name] = dict(update=r, audit=a, graph_sha256=digest(image / "graph.pages"))
    write(root, "small", result)


def checkpoints(args, image, op, count):
    if op == "insert":
        tags = np.fromfile(image / "tags.u64", dtype="<u8")
        return len(tags) == N//2 + count and np.array_equal(np.sort(tags), np.arange(len(tags), dtype="<u8"))
    dead = np.fromfile(image / "deleted.u32", dtype="<u4")[1:]
    samples = [matrix(sample(args.frozen, op, b, 0), "<u4").ravel() for b in range(1, count//BATCH+1)]
    return np.array_equal(dead, np.sort(np.concatenate(samples)))


def run_case(args, recipe):
    name, op, group, drop, batches = recipe
    saved = args.output / (name + "-results.json")
    if saved.exists():
        r = json.loads(saved.read_text())
        if len(r["updates"]) != batches:
            raise RuntimeError("archived case incomplete: " + name)
        for f, rec in r["archive"].items():
            if digest(archived_image(args, name) / f) != rec["sha256"]:
                raise RuntimeError("archived case identity changed: " + name)
        return r
    return run_attempt(args, recipe, f"{name}-a{int(time.time())}")


def guarded_update(args, image, plan, stem, options, angle, op, side):
    # Dense append starts on coordinate and PQ page boundaries. Only graph
    # pages are overwritten before the next-state sidecars are published.
    with tempfile.TemporaryDirectory(prefix="preimage-", dir=str(args.output)) as folder:
        snapshot = Path(folder) / "graph.pages"
        direct_copy(image / "graph.pages", snapshot, direct_src=True)
        sizes = {f: (image / f).stat().st_size for f in ("coordinates.pages", "pq.pages")}
        while True:
            try:
                return measured(args, image, plan, stem, options, angle)
            except InterruptedError as error:
                if op == "insert":
                    for f, size in sizes.items():
                        os.truncate(str(image / f), size)
                shutil.copyfile(snapshot, image / "graph.pages")
                for path in side.iterdir():
                    path.unlink()
                progress(args.output, stem + " 作废重跑", str(error))


def run_attempt(args, recipe, prefix):
    name, op, group, drop, batches = recipe
    started = time.monotonic()
    angle = 0 if group == "G1" else 10
    initial = N//2 if op == "insert" else N
    end = initial + (BATCH*batches if op == "insert" else 0)
    options = policy(op, group, drop) + ["--max-points", end]
    deferred = "--deferred-backlinks" in options
    result = dict(op=op, group=group, drop=drop, updates=[], audits=[], queries=[], repacks=[], archive={})
    with staging(args, "paper-" + prefix, stage_bytes(args, end) + 512*2**20) as image:
        status(args, "STAGING", case=name)
        staged_input(args, image, op, args.frozen/(op+"-dense"), args.frozen)
        settle_update(args, image, prefix)
        for batch in range(1, batches+1):
            stem = f"{prefix}-{batch:02d}"
            plan = args.output / (stem + ".txt")
            # Keep sidecars on the work volume so publication uses same-device renames.
            side = image / "next-state"
            side.mkdir()
            first = sample(args.frozen, op, batch, 0)
            second = sample(args.frozen, op, batch, 1) if op == "insert" else "-"
            plan.write_text(f"{batch} {op} {first} {second}\n", encoding="ascii")
            if op == "insert" and metadata(image)[0] % 32:
                raise RuntimeError("dense append must start on a fresh PQ and coordinate page")
            raw = guarded_update(args, image, plan, stem, options+output_options(image, side, deferred),
                                 angle, op, side)
            rows = log_rows(raw)
            if len(rows) != 2 or rows[0]["phase"] != op or rows[1]["phase"] != "audit":
                raise RuntimeError("unexpected update report: " + stem)
            update, audit = rows
            team = update["insert_threads" if op == "insert" else "merge_threads"]
            if (team != 8 or update["points"] != BATCH or update["batch"] != batch or
                    update["pq_page_bytes"] != 4096 or update["shared_cache_bytes"] or not update["uniform_update_simd"] or
                    "unreachable_live" not in audit or (op == "insert" and audit["new_zero_indegree"])):
                raise RuntimeError("production configuration or structural audit failed: " + stem)
            publish_snapshot(raw, image, side)
            side.rmdir()
            if not checkpoints(args, image, op, batch*BATCH):
                raise RuntimeError("persisted tags or deletion IDs differ: " + stem)
            maintenance = None
            if group == "G3" and batch % 5 == 0 and drop != "no-repack":
                maintenance = repack(args, image, prefix, batch)
                result["repacks"].append(maintenance)
            q = args.inputs / "ground-truth" / f"{op}-{batch*BATCH:06d}"
            plan = args.output / (stem+"-query.txt")
            plan.write_text(query_line(batch, q, 100, 0.5), encoding="ascii")
            raw = measured(args, image, plan, "check-"+stem, state_flags(image)+["--query-threads", 8], 0)
            query, = log_rows(raw)
            if query["phase"] != "query" or query["L"] != 100 or query["alpha"] != 0.5:
                raise RuntimeError("fixed query differs from requested parameters")
            update["inclusive_seconds"] = update["seconds"] + (maintenance["seconds"] if maintenance else 0)
            result["updates"].append(update)
            result["audits"].append(audit)
            result["queries"].append(query)
            write(args.output, prefix+"-progress", result)
            progress(args.output, f"{name} · 批次 {batch}/{batches}",
                     "{:.2f} 点/秒，固定 L 召回 {:.2%}。".format(BATCH/update["inclusive_seconds"], query["recall"]))
        if batches == 10:
            result["archive"] = archive(args, name, image, op)
    result["elapsed_seconds"] = time.monotonic()-started
    write(args.output, name+"-results", result)
    return result


def stage_query_images(args, cases, parent):
    parent.mkdir()
    seen = {}
    for case in cases:
        image = archived_image(args, case)
        identity = json.loads((args.output / (case+"-results.json")).read_text())["archive"]
        work = parent / case
        work.mkdir()
        for f, record in sorted(identity.items()):
            dst = work / f
            source = image / f
            sha = record["sha256"]
            if f in ("coordinates.pages", "pq.pages") and (f, sha) in seen:
                os.link(str(seen[f,sha]), str(dst))
            else:
                shutil.copyfile(source, dst)
                if f in ("coordinates.pages", "pq.pages"):
                    seen[f,sha] = dst
            if digest(dst) != sha:
                raise RuntimeError("paired query image differs: " + str(dst))
        for p in work.iterdir():
            with p.open("rb") as stream:
                os.fsync(stream.fileno())


def query_projection(args, cases):
    seen = set()
    bytes_total = 512*2**20
    for case in cases:
        records = json.loads((args.output / (case+"-results.json")).read_text())["archive"]
        for f, rec in records.items():
            key = (f, rec["sha256"])
            if f not in ("coordinates.pages", "pq.pages") or key not in seen:
                bytes_total += rec["bytes"]
            seen.add(key)
    return bytes_total


def final_query(args, op, names, label):
    marker = args.output / (label+"-query-results.json")
    if marker.is_file():
        return
    tune = args.inputs / "tune-truth" / (op+"-200000")
    report = args.inputs / "ground-truth" / (op+"-200000")
    entries = max(metadata(archived_image(args, case))[3] for case in names)
    depths = sorted(set([int(v) for v in GRID if v >= entries] + [3072, 4096]))
    # Tune each final point on its own graph using the frozen tuning cohort.
    full = {str(alpha):depths for alpha in ALPHAS}
    selection = {}
    tune_plan = args.output / (label+"-tune.txt")
    query_jobs(tune_plan, tune, full)
    for name in names:
        status(args, "TUNING_FINAL", case=name, comparison=label)
        raw = args.output / (label+"-tune-"+name+".jsonl")
        image = archived_image(args, name)
        execute(args.output / (label+"-tune-"+name+".log"),
                PREP+command(args,image,tune_plan,raw,state_flags(image)+["--dram","--query-threads",8],0,device=PMEM),
                os.environ)
        rows = query_rows(raw, full)
        selected = {}
        for alpha in full:
            bounds = bracket([rows[alpha,L] for L in depths])
            if bounds is None:
                selected[alpha] = depths[-5:]
            else:
                lo, hi, _ = bounds
                l, h = depths.index(lo["L"]), depths.index(hi["L"])
                selected[alpha] = depths[max(0,l-2):h+3]
        selection[name] = selected
    write(args.output,label+"-query-grid",selection)
    results = {name:[] for name in names}
    with staging(args, "paper-"+label+"-paired", query_projection(args,names)) as parent:
        status(args,"STAGING_STATIC",case=label)
        stage_query_images(args,names,parent)
        status(args,"SETTLING_STATIC",case=label,seconds=600)
        time.sleep(600)
        for r in range(3):
            order = names[r%len(names):] + names[:r%len(names)]
            for name in order:
                plan = args.output / (label+"-"+name+"-formal.txt")
                query_jobs(plan,report,selection[name])
                image = parent / name
                raw = measured(args,image,plan,f"static-{label}-{name}-r{r+1}",state_flags(image)+["--query-threads",8],0,10)
                rows = query_rows(raw,selection[name])
                arm = {}
                for alpha,Ls in selection[name].items():
                    hit = bracket([rows[alpha,L] for L in Ls])
                    if hit is None:
                        arm[alpha] = dict(error="95% ID recall outside measured interval")
                        continue
                    lo,hi,w = hit
                    arm[alpha] = dict(mean_us=lo["mean_us"]*(1-w)+hi["mean_us"]*w,
                                      pq_pages=lo["pq_read_pages"]/lo["queries"]*(1-w)+hi["pq_read_pages"]/hi["queries"]*w,
                                      lower=lo["L"], upper=hi["L"], lo_recall=lo["recall"],hi_recall=hi["recall"])
                results[name].append(arm)
                write(args.output,label+"-query-progress",results)
    write(args.output,label+"-query-results",results)
    progress(args.output, label + " 三轮配对完成", "五个 α，95% ID Recall@10 内插结果已记录。")


def run(args):
    args.output.mkdir(parents=True,exist_ok=True)
    args.ablations_archive.mkdir(parents=True,exist_ok=True)
    if not (args.output / "PROGRESS.md").is_file():
        progress(args.output,"正式实验执行清单",CHECKLIST)
    status(args,"VERIFYING_INPUTS")
    preflight(args)
    status(args,"VERIFYING_SMALL")
    small(args)
    for case in MAIN:
        run_case(args,case)
    for op in ("insert","delete"):
        final_query(args,op,[f"{g}-{op}" for g in ("G1","G2","G3")],op+"-main")
    for case in ABLATIONS:
        run_case(args,case)
    labels = ["G3-insert"]+[case[0] for case in ABLATIONS if case[1]=="insert" and case[-1]==10]
    final_query(args,"insert",labels,"insert-ablation")
    status(args,"REPORTING")
    execute(args.output / "report.log",
            [sys.executable, Path(__file__).with_name("report_laion2m_paper.py"),args.output],os.environ)
    progress(args.output,"正式实验完成","主对比、消融与配对查询完成，已生成报告。本轮 G4 留作可选后续。")
    status(args,"COMPLETE",report=str(args.output/"LAION2M-PAPER-REPORT.md"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=("formal","preflight"))
    for field in ("output","inputs","experiment","lock","stage","driver","ablations_archive"):
        parser.add_argument(field,type=Path)
    args = parser.parse_args()
    args.frozen=args.inputs/"measurements/pq-update-round5-20261129"
    args.output.mkdir(parents=True,exist_ok=True)
    try:
        if args.mode=="formal":
            run(args)
        else:
            preflight(args)
            small(args)
            status(args,"PREFLIGHT_PASSED")
    except Exception as error:
        progress(args.output,"队列停止",str(error))
        status(args,"STOPPED",error=str(error))
        raise


if __name__ == "__main__":
    main()
