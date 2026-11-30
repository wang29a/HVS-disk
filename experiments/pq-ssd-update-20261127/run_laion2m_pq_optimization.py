"""Measure the first round of batch-local PQ and coordinate I/O changes."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import struct
import time

import numpy as np

from nvme_capacity import capacity
from prepare_laion2m import N
from prepare_smoke import ALPHAS, digest, matrix, write_matrix
from run_followup_gates import LARGE_DEPTHS, progress
from run_laion2m_performance import check_layout, cpus, insertion_phases, records
from run_laion2m_updates import DEVICE, stage
from run_matched_gate import exact_layout, matched, read_port_layout
from run_smoke import execute, write

PAGE = 8192
MIB = 2**20
POINTS = 2000
INSERT = (
    ("baseline", ()), ("pq-full", ("--pq-cache", 100)),
    ("pq-lru-1", ("--pq-cache", 1)), ("pq-lru-5", ("--pq-cache", 5)),
    ("pq-lru-20", ("--pq-cache", 20)), ("pq-bfs", ("--pq-order",)),
    ("l-ins-100", ("--l-ins", 100)), ("l-ins-150", ("--l-ins", 150)),
)
DELETE = (
    ("delete-baseline", ()), ("delete-coord-lru-1", ("--coordinate-cache", 1)),
    ("delete-coord-lru-5", ("--coordinate-cache", 5)),
)


def bfs_order(layout):
    meta = (layout / "index.meta").read_bytes()
    n, _, _, degree, slots, per, count = struct.unpack_from("<5IQI", meta)
    if (degree, slots, per) != (40, 2, 25) or not 0 < count <= n:
        raise RuntimeError("BFS needs the compact Merge-2 topology")
    seeds = struct.unpack_from("<{}I".format(count), meta, 32)
    graph = np.memmap(layout / "graph.pages", dtype="u1", mode="r")
    graph_pages = (n + per - 1) // per
    if graph.nbytes != graph_pages * PAGE:
        raise RuntimeError("unexpected graph file length")
    rows = np.ndarray((graph_pages, per, 81), dtype="<u4", buffer=graph,
                      strides=(PAGE, 324, 4)).reshape(-1, 81)[:n]
    degrees = rows[:, 0]
    if np.any(degrees > 40):
        raise RuntimeError("invalid graph degree during BFS")
    order = []
    seen = bytearray(n)

    def visit(node):
        if node >= n:
            raise RuntimeError("invalid graph ID during BFS")
        if not seen[node]:
            seen[node] = 1
            order.append(node)

    for seed in seeds:
        visit(seed)
    head = 0

    def drain():
        nonlocal head
        while head < len(order):
            node = order[head]
            head += 1
            for target_id in rows[node, 1:1+2*int(degrees[node]):2]:
                visit(int(target_id))

    drain()
    reachable = head
    for node in range(n):
        if not seen[node]:
            visit(node)
            drain()
    return np.asarray(order, dtype="<u4"), reachable


def reorder_pq(layout, original_pq, target):
    permutation, reachable = bfs_order(layout)
    n = len(permutation)
    positions = np.empty(n, dtype="<u4")
    positions[permutation] = np.arange(n, dtype="<u4")
    original = np.memmap(original_pq, mode="r", dtype="u1").reshape(-1, 128)
    if original.nbytes != ((n + 63) // 64) * PAGE:
        raise RuntimeError("unexpected source PQ page file length")
    target.mkdir()
    dest = target / "pq.pages"
    reordered = original.copy()
    reordered[:n] = original[permutation]
    if not np.array_equal(reordered[positions], original[:n]):
        raise RuntimeError("reordered PQ differs when restored to ID order")
    reordered.tofile(dest)
    positions.tofile(target / "positions.u32")
    write(target, "identity", dict(n=n, entry_reachable=reachable,
          topology_sha256=digest(layout / "graph.pages"), original_pq_sha256=digest(original_pq),
          reordered_pq_sha256=digest(dest), mapping_sha256=digest(target / "positions.u32")))


def replay(driver, image, plan, raw, options, device=DEVICE):
    return [driver, "--ssd-replay", image, 10, 0, 0, "-", plan, device, raw, 0, *options]


def invariant_smoke(args):
    root = args.output
    work = root / "smoke"
    work.mkdir()
    initial = args.experiment / "small/compact"
    bfs = work / "bfs"
    reorder_pq(initial, initial / "pq.pages", bfs)
    plan = work / "insert.txt"
    vectors = []
    for axis in ("x", "y"):
        path = work / (axis + ".bin")
        write_matrix(path, matrix(args.experiment / ("small/insert-" + axis + ".bin"), "<f4")[:128])
        vectors.append(path)
    plan.write_text("1 insert {} {}\n".format(*vectors), encoding="ascii")
    bind = ["nice", "-n", 10, "numactl", "--physcpubind=60-63", "--membind=2"]
    device = Path("/sys/block/pmem0/stat")
    for case, flags in INSERT[:6]:
        image = work / case
        shutil.copytree(initial, image)
        selected = list(flags)
        if case == "pq-bfs":
            shutil.copyfile(bfs / "pq.pages", image / "pq.pages")
            selected.append(bfs / "positions.u32")
        raw = work / (case + ".jsonl")
        execute(work / (case + ".log"), bind + replay(args.driver, image, plan, raw, selected, device), os.environ)
        rows, _ = records(raw, "insert", 128, 1)
        if case == "baseline":
            continue
        if (digest(image / "graph.pages") != digest(work / "baseline/graph.pages")
                or digest(Path(str(raw)+".meta")) != digest(work / "baseline.jsonl.meta")):
            raise RuntimeError("PQ caching or reordering changed single-thread insertion output: " + case)
        if case == "pq-full" and (rows[0]["pq_read_pages"] or rows[0]["shared_cache_misses"]):
            raise RuntimeError("PQ memory upper bound submitted a read during insertion")
        if case.startswith("pq-lru") and rows[0]["shared_cache_misses"] != rows[0]["pq_read_pages"]:
            raise RuntimeError("shared PQ misses and submitted reads differ: " + case)
    delete = args.experiment / "delete-gate-aligned"
    plan = work / "delete.txt"
    plan.write_text("1 delete {} -\n".format(delete / "delete.bin"), encoding="ascii")
    for case, flags in DELETE:
        image = work / case
        shutil.copytree(delete / "initial", image)
        raw = work / (case + ".jsonl")
        execute(work / (case + ".log"), bind + replay(args.driver, image, plan, raw,
                ("--report-delete-indegree", *flags), device), os.environ)
        records(raw, "delete", 100, 1)
        if (digest(image / "graph.pages") != digest(work / "delete-baseline/graph.pages")
                or digest(Path(str(raw)+".meta")) != digest(work / "delete-baseline.jsonl.meta")):
            raise RuntimeError("coordinate cache changed deletion output: " + case)
    write(root, "smoke", dict(passed=True, executor_sha256=digest(args.driver)))


def run_quality(args):
    root = args.output
    source = args.experiment / "followup-aligned"
    query = source / "g2-report"
    if args.l_ins not in (100, 150, 200):
        raise RuntimeError("invalid 100K depth")
    directory = root / ("quality-l{}".format(args.l_ins))
    directory.mkdir()
    binding = {100: "48-51", 150: "52-55", 200: "56-59"}[args.l_ins]
    bind = ["nice", "-n", 10, "numactl", "--physcpubind=" + binding, "--membind=2"]
    plan = directory / "plan.txt"
    plan.write_text("1 insert {} {}\n".format(source / "g2-insert-x.bin", source / "g2-insert-y.bin"),
                    encoding="ascii")
    image = directory / "updated"
    raw = directory / "update.jsonl"
    execute(directory / "update.log", bind + replay(args.driver, source / "g2-initial", plan, raw,
            ("--l-ins", args.l_ins, "--dram-export", image), Path("/sys/block/pmem0/stat")), os.environ)
    records(raw, "insert", 10000, 1)
    if digest(image / "coordinates.pages") != digest(source / "g2-full/coordinates.pages"):
        raise RuntimeError("100K updated coordinates differ from frozen inputs")
    entries, rows = read_port_layout(image)
    if len(rows) != 100000:
        raise RuntimeError("100K updated graph has wrong number of points")
    if args.l_ins == 200:
        for file in ("graph.pages", "index.meta", "pq.pages"):
            if digest(image / file) != digest(source / "g2-updated" / file):
                raise RuntimeError("L_ins=200 does not reproduce frozen 100K graph: " + file)
    manifest = exact_layout(directory / "exact", image / "coordinates.pages", entries, rows)
    results = {}
    for alpha in ALPHAS:
        jobs, scores = (directory / ("alpha-{}{}".format(alpha, suffix)) for suffix in (".jobs", ".json"))
        for grid in (LARGE_DEPTHS[:13], LARGE_DEPTHS):
            jobs.write_text("".join("L{} DEG_on {} 10 0 {}\n".format(depth, depth, alpha) for depth in grid))
            execute(directory / ("alpha-{}.log".format(alpha)), bind + [args.exact, manifest, query / "x.bin",
                    query / "y.bin", query / ("alpha-{}.bin".format(alpha)), query / ("gt-{}.bin".format(alpha)),
                    "-", scores, "dram", 4, 0, "exact", jobs, "-", 1], os.environ)
            raw_points = json.loads(scores.read_text())
            metric = matched([dict(p, expanded=p["graphs"][0]["expanded"]) for p in raw_points])
            if metric["expanded"] is not None:
                break
        results[str(alpha)] = metric
    write(directory, "results", dict(L_ins=args.l_ins, metrics=results, exact_sha256=digest(args.exact)))


def input_plans(args, out):
    x, y = (out / ("insert-" + axis + ".bin") for axis in ("x", "y"))
    for path, axis in ((x, "x"), (y, "y")):
        write_matrix(path, matrix(args.inputs / ("insert-" + axis + ".bin"), "<f4")[:POINTS])
    ids = out / "delete.bin"
    write_matrix(ids, matrix(args.inputs / "delete-order.bin", "<u4")[:POINTS])
    (out / "insert.txt").write_text("1 insert {} {}\n".format(x, y), encoding="ascii")
    (out / "delete.txt").write_text("1 delete {} -\n".format(ids), encoding="ascii")
    write(out, "input-identity", dict(executor_sha256=digest(args.driver),
                                    samples={path.name:digest(path) for path in (x, y, ids)}))


def measure(args, out, port, case, options, op):
    n = N // 2 if op == "insert" else N
    threads = 8 if op == "insert" else 1
    cpu_list = cpus(threads if op == "insert" else 4)
    image = args.stage / ("pqopt-" + case)
    raw = out / (case + ".jsonl")
    if Path(str(raw)+".meta").is_file():
        return records(raw, op, POINTS, 1)[0][0]
    count = n + (POINTS if op == "insert" else 0)
    disk_n = sum((count + per - 1) // per for per in (2, 64, 25))
    backing = args.inputs / "shared"
    pivots = sum((backing / (axis + "_pq_pivots.bin")).stat().st_size for axis in ("emb", "loc"))
    env = dict(os.environ, OMP_DYNAMIC="FALSE", OMP_PROC_BIND="close",
               OMP_PLACES=",".join("{" + str(cpu) + "}" for cpu in cpu_list))
    flags = ["--insert-threads", threads] if op == "insert" else ["--report-delete-indegree"]
    flags.extend(options)
    with args.lock.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if image.exists():
            raise RuntimeError("unexpected existing staging image")
        with capacity(args.stage, disk_n*PAGE + pivots + 64*MIB, out, image.name):
            try:
                stage(image, port, backing, n, args.inputs / (op + "-centers.bin"))
                if case == "pq-bfs":
                    bfs = out / "bfs"
                    identity = json.loads((bfs / "identity.json").read_text())
                    if digest(image / "pq.pages") != identity["original_pq_sha256"]:
                        raise RuntimeError("BFS original PQ identity mismatch")
                    shutil.copyfile(bfs / "pq.pages", image / "pq.pages")
                    if digest(image / "pq.pages") != identity["reordered_pq_sha256"]:
                        raise RuntimeError("BFS copied PQ identity mismatch")
                    flags.append(bfs / "positions.u32")
                write(out, "status", dict(state="SETTLING", case=case))
                time.sleep(600)
                write(out, "status", dict(state="MEASURING", case=case))
                bind = ["numactl", "--physcpubind=" + ",".join(map(str, cpu_list)), "--membind=3"]
                execute(out / (case + ".log"), bind + replay(args.driver, image, out / (op + ".txt"), raw, flags), env)
            finally:
                if image.is_dir():
                    shutil.rmtree(image)
    row = records(raw, op, POINTS, 1)[0][0]
    if op == "insert" and row["insert_threads"] != 8:
        raise RuntimeError("unexpected insert thread count")
    if case == "pq-full" and (row["pq_read_pages"] or row["shared_cache_misses"]):
        raise RuntimeError("full PQ preload did not cover all in-batch reads")
    write(out, "status", dict(state="CASE_COMPLETE", case=case, points_per_s=row["points_per_s"]))
    progress(args.experiment, "PQ 读页优化 · " + case,
             "{:.2f} 点/秒，PQ {:.2f}、坐标 {:.2f}、拓扑 {:.2f} 页/点。".format(
                 row["points_per_s"], row["pq_read_pages"]/POINTS, row["coordinates_read_pages"]/POINTS,
                 row["topology_read_pages"]/POINTS))
    return row


def measure_all(args):
    out = args.output
    input_plans(args, out)
    insert = check_layout(args.inputs, "insert", "off")
    delete = check_layout(args.inputs, "delete", "off")
    if not (out / "bfs/identity.json").is_file():
        baseline_pq = args.inputs / "measurements/updates/tune-insert/pq.pages"
        reorder_pq(insert, baseline_pq, out / "bfs")
    for op, trials, port in (("insert", INSERT, insert), ("delete", DELETE, delete)):
        for case, flags in trials:
            if any(out.glob("error-quality-l*.json")):
                raise RuntimeError("a concurrent 100K graph audit or evaluation failed")
            measure(args, out, port, case, flags, op)
    write(out, "ssd-complete", dict(passed=True))


def hit_rate(row):
    hits, misses = row["shared_cache_hits"], row["shared_cache_misses"]
    return "{:.1%}".format(hits/(hits+misses)) if hits+misses else "无缓存"


def write_report(args):
    out = args.output
    if not (out / "ssd-complete.json").is_file():
        raise RuntimeError("NVMe3 measurements are incomplete")
    insert = [(case, records(out / (case + ".jsonl"), "insert", POINTS, 1)[0][0]) for case, _ in INSERT]
    delete = [(case, records(out / (case + ".jsonl"), "delete", POINTS, 1)[0][0]) for case, _ in DELETE]
    lines = ["# Laion 候选搜索 PQ 读取优化第一轮", "",
             "插入从同一张 100 万点初始图出发，用相同的前 2,000 点、8 线程和 NVMe3 O_DIRECT，每组一轮。删除用 200 万点初始图、相同前 2,000 个删除 ID，保持现有单线程合并。每组独立复制并静置 10 分钟。更新计时和设备计数均排除加载、静置和批后审计。", "",
             "| 配置 | 点/秒 | PQ / 坐标 / 拓扑读页/点 | 缓存 MiB | 共享缓存命中率 | 读 / 写 IOPS | 读 / 写 MiB/s | 峰值 RSS MiB |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for case, row in insert:
        sec = row["seconds"]
        pages = tuple(row[f+"_read_pages"]/POINTS for f in ("pq", "coordinates", "topology"))
        lines.append("| {} | {:.2f} | {:.2f} / {:.2f} / {:.2f} | {:.2f} | {} | {:.0f} / {:.0f} | {:.1f} / {:.1f} | {:.1f} |".format(
            case, row["points_per_s"], *pages, row["shared_cache_bytes"]/MIB, hit_rate(row),
            row["device_reads"]/sec, row["device_writes"]/sec, row["device_read_bytes"]/sec/MIB,
            row["device_write_bytes"]/sec/MIB, row["peak_rss_kib_process"]/1024))
    full = dict(insert)["pq-full"]
    info = json.loads((out / "bfs/identity.json").read_text())
    lines += ["", "全 PQ 预载 {:.3f} 秒、{:,} 页，计入预载后 {:.2f} 点/秒。命中率以到达共享缓存的读页请求为分母，排除私有页命中和批次修改页。BFS 映射 {:.2f} MiB，入口遍历覆盖 {:,} 个初始节点，其余按 ID 补作遍历根。".format(
        full["preload_seconds"], full["preload_pages"], POINTS/(full["seconds"]+full["preload_seconds"]),
        (out / "bfs/positions.u32").stat().st_size/MIB, info["entry_reachable"]), "",
        "| 配置 | 搜索 | 新点剪枝 | 反向重剪 | 其余反向边处理 | 其他 | 写回 / 墙钟 |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for case, row in insert:
        search, prune, reprune, reverse, flush, other = insertion_phases([row])
        times = (search, prune, reprune, reverse, other)
        lines.append("| {} | ".format(case) + " | ".join("{:.1%}".format(t/sum(times)) for t in times) +
                     " | {:.1%} |".format(flush/row["seconds"]))
    lines += ["", "阶段占比按累计工作线程时间计算，包含 I/O 等待。写回为串行，按批次墙钟计算。", "",
              "## 10 万点图质量", "",
              "同一张 9 万初始图以单线程插入相同的 1 万点，固定 C_ins=100。用冻结报告集及同一个精确导航器按 95% ID Recall@10 内插，括号内为相对 L_ins=200 增量图的展开数变化。", "",
              "| α | L_ins=200 | L_ins=150 | L_ins=100 |", "|---:|---:|---:|---:|"]
    quality = {n:json.loads((out / ("quality-l{}".format(n)) / "results.json").read_text())["metrics"]
               for n in (100, 150, 200)}
    for alpha in ALPHAS:
        vals = {n:quality[n][str(alpha)]["expanded"] for n in quality}
        ref = vals[200]
        text = ["{:.2f}".format(ref) if ref is not None else "未夹住"]
        for n in (150, 100):
            v = vals[n]
            text.append("{:.2f}（{:+.2%}）".format(v, v/ref-1) if v is not None and ref is not None else "未夹住")
        lines.append("| {} | {} |".format(alpha, " | ".join(text)))
    lines += ["", "## ACTIVE 删除坐标页缓存（边距离关）", "",
              "| 配置 | 点/秒 | 坐标读页/点 | 缓存 MiB | 命中率 |",
              "|---|---:|---:|---:|---:|"]
    for case, row in delete:
        lines.append("| {} | {:.2f} | {:.2f} | {:.2f} | {} |".format(
            case, row["points_per_s"], row["coordinates_read_pages"]/POINTS, row["shared_cache_bytes"]/MIB, hit_rate(row)))
    report = out / "PQ-READ-OPTIMIZATION-REPORT.md"
    report.write_text("\n".join(lines)+"\n", encoding="utf-8")
    write(out, "status", dict(state="COMPLETE", report=str(report)))
    progress(args.experiment, "PQ 读页优化第一轮完成", "NVMe3 测量与 10 万点质量比较均结束，报告见 " + str(report) + "。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("smoke", "ssd", "quality", "report"))
    for name in ("output", "inputs", "experiment", "stage", "lock", "driver", "exact"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--l-ins", type=int)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        {"smoke":invariant_smoke, "ssd":measure_all, "quality":run_quality, "report":write_report}[args.phase](args)
    except Exception as error:
        label = args.phase if args.l_ins is None else "quality-l{}".format(args.l_ins)
        write(args.output, "error-" + label, dict(state="STOPPED", error=str(error)))
        progress(args.experiment, "PQ 读页优化停止 · " + label, str(error))
        raise
