"""Replay the second insertion round and the first deletion prefilter round."""

import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import struct
import subprocess
import time

import numpy as np

from nvme_capacity import capacity
from prepare_laion2m import N
from prepare_smoke import ALPHAS, digest, matrix, sqdist, write_matrix, write_pages
from run_followup_gates import LARGE_DEPTHS, progress
from run_laion2m_performance import check_layout, insertion_phases, log_rows, records
from run_laion2m_pq_optimization import MIB, PAGE, POINTS, input_plans
from run_laion2m_updates import DEVICE, stage
from run_matched_gate import exact_layout, matched, read_port_layout
from run_smoke import execute, write


INSERTS = (("baseline", False, 200), ("bfs", True, 200), ("l100", False, 100), ("bfs-l100", True, 100))
DELETES = (("active", 10, 0), ("active-k40", 10, 40), ("active-k60", 10, 60),
           ("active-k100", 10, 100), ("deg", 0, 0), ("deg-k60", 0, 60))
GRID = (16, 24, 32, 48, 64, 96, 100, 128, 160, 200, 256, 384, 512, 768, 1024, 1536, 2048)
PMEM = Path("/sys/block/pmem0/stat")


def command(args, image, plan, raw, flags=(), angle=10, seconds=0, device=DEVICE):
    return [args.driver, "--ssd-replay", image, angle, 0, 0, "-", plan, device, raw, seconds, *flags]


def bind(cpus, node):
    return ["numactl", "--physcpubind=" + cpus, "--membind=" + str(node)]


def status(args, state, **fields):
    write(args.output, "status", dict(state=state, **fields))


def previous_bfs(args):
    return args.inputs / "measurements/pq-read-opt-20261128/bfs"


def configure_bfs(source, image):
    identity = json.loads((source / "identity.json").read_text())
    for file, expected in ((image / "graph.pages", "topology_sha256"),
                           (image / "pq.pages", "original_pq_sha256"),
                           (source / "pq.pages", "reordered_pq_sha256"),
                           (source / "positions.u32", "mapping_sha256")):
        if digest(file) != identity[expected]:
            raise RuntimeError("BFS identity mismatch: " + str(file))
    shutil.copyfile(source / "pq.pages", image / "pq.pages")
    if digest(image / "pq.pages") != identity["reordered_pq_sha256"]:
        raise RuntimeError("copied BFS PQ does not match")
    return ["--pq-order", source / "positions.u32"]


def stage_bytes(args, end):
    pages = sum((end + m - 1)//m for m in (2, 25, 64))
    pivots = sum((args.inputs / "shared" / (s + "_pq_pivots.bin")).stat().st_size for s in ("emb", "loc"))
    return pages*PAGE + pivots + 64*MIB


def stage_graph(args, path, op):
    n = N//2 if op == "insert" else N
    stage(path, check_layout(args.inputs, op, "off"), args.inputs / "shared", n,
          args.inputs / (op + "-centers.bin"))


def emit_plans(args):
    out = args.output
    input_plans(args, out)
    old_identity = json.loads((args.inputs / "measurements/pq-read-opt-20261128/input-identity.json").read_text())
    identity = json.loads((out / "input-identity.json").read_text())
    if old_identity["samples"] != identity["samples"]:
        raise RuntimeError("2,000-point sample differs from first round")
    vectors = [matrix(args.inputs / ("insert-" + axis + ".bin"), "<f4") for axis in ("x", "y")]
    lines = []
    for b in range(5):
        files = [out / "decay-{}-{}.bin".format(axis, b+1) for axis in ("x", "y")]
        for f, v in zip(files, vectors):
            write_matrix(f, v[b*20000:(b+1)*20000])
        lines.append("{} insert {} {}\n".format(b+1, *files))
    (out / "decay.txt").write_text("".join(lines), encoding="ascii")
    identity["decay"] = {f.name:digest(f) for f in sorted(out.glob("decay-?-*.bin"))}
    write(out, "input-identity", identity)


def measure(args, name, op, flags=(), bfs=False, angle=10, size=POINTS, batches=1, profile=False):
    out = args.output
    if any((out / ("error-" + label + ".json")).is_file()
           for label in ("prepare_quality", "tune", *(arm for arm,_,_ in DELETES))):
        raise RuntimeError("an independent correctness or tuning task failed")
    raw = out / (name + ".jsonl")
    if Path(str(raw)+".meta").is_file():
        return records(raw, op, size, batches)[0]
    config = list(flags)
    config.extend(("--insert-threads", 8) if op == "insert" else ("--report-delete-indegree",))
    plan = out / (("decay" if batches > 1 else op) + ".txt")
    n = N//2 if op == "insert" else N
    image = args.stage / ("pq-round2-" + name)
    with args.lock.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if image.exists():
            raise RuntimeError("existing round-two staging image: " + str(image))
        with capacity(args.stage, stage_bytes(args, n + (size*batches if op == "insert" else 0)), out, name):
            try:
                stage_graph(args, image, op)
                if bfs:
                    config.extend(configure_bfs(previous_bfs(args), image))
                prefix = bind("72-79" if op == "insert" else "72-75", 3)
                if profile:
                    config.append("--detail-profile")
                    prefix += ["perf", "record", "--clockid", "mono", "-e", "cycles:u", "-F", 97,
                               "--call-graph", "dwarf,8192", "-o", out / (name + ".perf.data"), "--"]
                status(args, "SETTLING", case=name)
                time.sleep(600)
                status(args, "MEASURING", case=name)
                execute(out / (name + ".log"), prefix + command(args, image, plan, raw, config, angle), os.environ)
            finally:
                if image.is_dir():
                    shutil.rmtree(image)
    rows, _ = records(raw, op, size, batches)
    if op == "insert" and any(r["insert_threads"] != 8 for r in rows):
        raise RuntimeError("unexpected update worker count")
    progress(args.experiment, "PQ 更新优化第二轮 · " + name,
             "{} 批通过结构审计，平均 {:.2f} 点/秒。".format(batches, size*batches/sum(r["seconds"] for r in rows)))
    return rows


def query_jobs(path, cohort, grid):
    path.write_text("".join("0 query {} {} {}\n".format(cohort, L, alpha)
                            for alpha in reversed(ALPHAS) for L in grid[str(alpha)]), encoding="ascii")


def query_rows(raw, grid):
    result = {(str(r["alpha"]), r["L"]):r for r in log_rows(raw) if r["phase"] == "query"}
    if set(result) != {(a,L) for a, values in grid.items() for L in values}:
        raise RuntimeError("query sweep rows do not match the plan")
    return result


def bracket(rows):
    for r in rows:
        if abs(r["recall"] - .95) < 1e-12:
            return r, r, 0.0
    for lo, hi in zip(rows, rows[1:]):
        if lo["recall"] < .95 < hi["recall"]:
            return lo, hi, (.95-lo["recall"])/(hi["recall"]-lo["recall"])
    return None


def tune_queries(args):
    out = args.output
    initial = args.inputs / "measurements/updates/tune-insert"
    identity = json.loads((previous_bfs(args) / "identity.json").read_text())
    if digest(initial / "graph.pages") != identity["topology_sha256"]:
        raise RuntimeError("static tuning image differs from the frozen topology")
    plan = out / "query-tune.txt"
    entries, = struct.unpack_from("<I", (initial / "index.meta").read_bytes(), 28)
    eligible = [depth for depth in GRID if depth >= entries]
    if not eligible:
        raise RuntimeError("static query grid is below the frozen entry count")
    grid = {str(alpha):eligible for alpha in ALPHAS}
    query_jobs(plan, args.inputs / "tune-truth/insert-000000", grid)
    raw = out / "query-tune.jsonl"
    execute(out / "query-tune.log", ["nice", "-n", 10] + bind("56-63", 2) +
            command(args, initial, plan, raw, ("--dram", "--query-threads", 8), device=PMEM), os.environ)
    results = query_rows(raw, grid)
    selected = {}
    for key in grid:
        bounds = bracket([results[key,L] for L in eligible])
        if bounds is None:
            raise RuntimeError("tuning cannot bracket 95% ID recall at alpha=" + key)
        low, high = eligible.index(bounds[0]["L"]), eligible.index(bounds[1]["L"])
        selected[key] = eligible[max(0,low-2):min(len(eligible),high+3)]
    write(out, "query-depths", selected)


def measure_query_pair(args):
    out = args.output
    target = out / "query-results.json"
    if target.is_file():
        return
    grid = json.loads((out / "query-depths.json").read_text())
    plan = out / "query-report.txt"
    query_jobs(plan, args.inputs / "ground-truth/insert-000000", grid)
    root = args.stage / "pq-round2-static-pair"
    results, reference = {}, None
    with args.lock.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if root.exists():
            raise RuntimeError("existing static pair staging")
        with capacity(args.stage, 2*stage_bytes(args, N//2), out, "static-pair"):
            try:
                root.mkdir()
                for arm in ("id", "bfs"):
                    stage_graph(args, root / arm, "insert")
                bfs_flags = configure_bfs(previous_bfs(args), root / "bfs")
                status(args, "SETTLING", case="static-pair")
                time.sleep(600)
                for rep, arms in enumerate((("id","bfs"), ("bfs","id"), ("id","bfs")), 1):
                    for arm in arms:
                        status(args, "MEASURING_STATIC", arm=arm, repetition=rep)
                        label = "query-{}-r{}".format(arm, rep)
                        raw = out / (label + ".jsonl")
                        flags = ["--query-threads", 8] + (bfs_flags if arm == "bfs" else [])
                        execute(out / (label + ".log"), bind("72-79", 3) +
                                command(args, root / arm, plan, raw, flags, seconds=10), os.environ)
                        rows = query_rows(raw, grid)
                        fingerprints = {key:r["result_hash"] for key,r in rows.items()}
                        if reference is None:
                            reference = fingerprints
                        if fingerprints != reference:
                            raise RuntimeError("static top-10 results or expansion counts differ")
                        result = {}
                        for alpha, depths in grid.items():
                            points = [rows[alpha,L] for L in depths]
                            bounds = bracket(points)
                            if bounds is None:
                                result[alpha] = dict(bracket=None, recall=[p["recall"] for p in points])
                                continue
                            lo, hi, t = bounds
                            result[alpha] = dict(bracket=[lo["L"],hi["L"]],
                                 mean_us=lo["mean_us"]+t*(hi["mean_us"]-lo["mean_us"]),
                                 pq_pages=(1-t)*lo["pq_read_pages"]/lo["queries"]+t*hi["pq_read_pages"]/hi["queries"])
                        results[label] = result
                        write(out, "query-progress", results)
            finally:
                if root.is_dir():
                    shutil.rmtree(root)
    write(out, "query-results", results)
    progress(args.experiment, "BFS PQ 静态对照完成", "五个 α，8 线程，零缓存，配对三轮。搜索输出指纹全部一致。")


def prepare_quality(args):
    out = args.output / "quality-input"
    out.mkdir()
    followup = args.experiment / "followup-aligned"
    initial = followup / "g2-full"
    query = followup / "g2-report"
    # Same 0.1% deletion fraction as the 2M SSD run; deterministic local IDs.
    dead = np.random.RandomState(20261128).permutation(100000)[:100]
    live = np.flatnonzero(~np.isin(np.arange(100000), dead))
    ids = out / "delete.bin"
    write_matrix(ids, dead.astype("<u4").reshape(-1,1))
    np.save(out / "live.npy", live)
    (out / "plan.txt").write_text("1 delete {} -\n".format(ids), encoding="ascii")
    coords = np.memmap(initial / "coordinates.pages", mode="r", dtype="<f4", shape=(100000,1024))
    compact = coords[live]
    write_pages(out / "coordinates.pages", compact)
    qx,qy = [matrix(query / (axis + ".bin"), "<f4") for axis in ("x","y")]
    truth = {a:np.empty((len(qx), 10), dtype="<u4") for a in ALPHAS}
    for first in range(0, len(qx), 25):
        d1 = sqdist(qx[first:first+25], compact[:,:512])
        d2 = sqdist(qy[first:first+25], compact[:,512:])
        for a in ALPHAS:
            truth[a][first:first+len(d1)] = np.argsort(a*d1+(1-a)*d2, axis=1, kind="stable")[:,:10]
    for a in ALPHAS:
        write_matrix(out / ("gt-{}.bin".format(a)), truth[a])
    write(out, "identity", dict(deleted=100, deletion_sha256=digest(ids),
              topology_sha256=digest(initial / "graph.pages"),
              query_truth={str(a):digest(out / ("gt-{}.bin".format(a))) for a in ALPHAS}))


def evaluate_quality(args, name, angle, k):
    out = args.output / ("quality-" + name)
    out.mkdir()
    fixture = args.output / "quality-input"
    source = args.experiment / "followup-aligned"
    live = np.load(fixture / "live.npy")
    flags = ["--report-delete-indegree", "--dram-export", out / "updated"]
    if k:
        flags += ["--delete-prefilter", k]
    raw = out / "update.jsonl"
    cpu_set = {"active":"48-51", "active-k40":"48-51", "active-k60":"52-55",
               "active-k100":"52-55", "deg":"64-67", "deg-k60":"64-67"}[name]
    prefix = ["nice", "-n", 10] + bind(cpu_set, 2)
    execute(out / "update.log", prefix + command(args, source / "g2-full", fixture / "plan.txt", raw,
            flags, angle, device=PMEM), os.environ)
    records(raw, "delete", 100, 1)
    entries, rows = read_port_layout(out / "updated")
    remap = {int(node):i for i,node in enumerate(live)}
    manifest = exact_layout(out / "exact", fixture / "coordinates.pages", [remap[e] for e in entries],
                            [{remap[v]:intervals for v,intervals in rows[node].items()} for node in live])
    query = source / "g2-report"
    metrics = {}
    for a in ALPHAS:
        jobs, score = (out / ("alpha-{}{}".format(a, ext)) for ext in (".jobs",".json"))
        for grid in (LARGE_DEPTHS[:13], LARGE_DEPTHS):
            jobs.write_text("".join("L{} DEG_on {} 10 0 {}\n".format(L,L,a) for L in grid))
            execute(out / ("alpha-{}.log".format(a)), prefix + [args.exact, manifest, query/"x.bin", query/"y.bin",
                    query / ("alpha-{}.bin".format(a)), fixture / ("gt-{}.bin".format(a)), "-", score,
                    "dram",4,0,"exact",jobs,"-",1], os.environ)
            rows = json.loads(score.read_text())
            metric = matched([dict(row, expanded=row["graphs"][0]["expanded"]) for row in rows])
            if metric["expanded"] is not None:
                break
        metrics[str(a)] = metric
    write(out, "results", dict(metrics=metrics, k=k, exact_sha256=digest(args.exact)))


def smoke(args):
    out = args.output / "smoke"
    out.mkdir()
    source = args.experiment / "delete-gate-aligned"
    plan = out / "delete.txt"
    plan.write_text("1 delete {} -\n".format(source / "delete.bin"))
    for name, angle, k in DELETES:
        raw = out / (name + ".jsonl")
        flags = ["--report-delete-indegree", "--dram-export", out / name]
        if k:
            flags += ["--delete-prefilter", k]
        execute(out / (name+".log"), bind("64-67",2) +
                command(args, source/"initial", plan, raw, flags, angle, device=PMEM), os.environ)
        records(raw, "delete", 100, 1)
    initial = args.experiment / "small/compact"
    staged = out / "bfs"
    shutil.copytree(initial, staged)
    bfs = args.inputs / "measurements/pq-read-opt-20261128/smoke/bfs"
    bfs_flags = configure_bfs(bfs, staged)
    plan = out / "query.txt"
    cohort = args.experiment / "small/report"
    query_jobs(plan, cohort, {str(a):(100,) for a in ALPHAS})
    fingerprints = []
    for name, image, flags in (("id",initial,[]),("bfs",staged,bfs_flags)):
        raw = out / ("query-"+name+".jsonl")
        execute(out / ("query-"+name+".log"), bind("56-63",2) +
                command(args,image,plan,raw,["--dram","--query-threads",8,*flags],device=PMEM), os.environ)
        fingerprints.append([r["result_hash"] for r in log_rows(raw)])
    if fingerprints[0] != fingerprints[1]:
        raise RuntimeError("8-thread static search differs with BFS PQ order")
    write(args.output,"smoke",dict(passed=True,executor_sha256=digest(args.driver)))


def formal(args):
    emit_plans(args)
    for rep, variants in enumerate((INSERTS, INSERTS[::-1], INSERTS[1:]+INSERTS[:1]), 1):
        for name,bfs,depth in variants:
            measure(args, "insert-{}-r{}".format(name, rep), "insert", ("--l-ins", depth), bfs)
    measure(args, "profile-full", "insert", ("--pq-cache", 100), profile=True)
    measure(args, "profile-bfs", "insert", bfs=True, profile=True)
    measure(args, "decay", "insert", ("--l-ins",100), bfs=True, size=20000, batches=5)
    while not (args.output / "query-depths.json").is_file():
        if (args.output / "error-tune.json").exists():
            raise RuntimeError("static DRAM tuning failed")
        time.sleep(15)
    measure_query_pair(args)
    for name, angle, k in DELETES:
        measure(args, "delete-" + name, "delete", ("--delete-prefilter",k) if k else (), angle=angle)
    write(args.output, "ssd-complete", dict(passed=True))


SAMPLE = re.compile(r"\s(\d+)\.(\d{9}):\s+(\d+)\s+cycles:u:")


def cpu_category(stack):
    if not stack or all("[unknown]" in frame for frame in stack):
        return "未解析符号"
    head = " ".join(stack[:3]).lower()
    name = " ".join(stack).lower()
    for terms, label in (
        (("malloc", "calloc", "realloc", "_int_free", "operator new", "operator delete", "je_free", "tcache_", "sdalloc", "arena_dalloc"), "分配与释放"),
        (("memcpy", "memmove", "memset"), "内存复制与清零"),
        (("pthread_mutex", "pthread_rwlock", "lll_lock", "futex", "gomp_mutex"), "用户态同步"),
    ):
        if any(t in head for t in terms):
            return label
    for terms, label in (
        (("pareto_order",), "Pareto 排序"),
        (("pq_dist_lookup", "populate_chunk_distances", "deflate_vec", "dualpqscorer::operator()"), "PQ 计算与评分"),
        (("deg_prune", "prune_detailed", "prune_active_backlinks", "get_use_range", "exact_pair"), "精确距离与剪枝"),
        (("io_getevents", "io_submit", "read_requests", "linuxalignedfilereader"), "用户态 I/O 路径"),
    ):
        if any(t in name for t in terms):
            return label
    return "其余用户态"


def profile_summary(args, label, row, classifier=cpu_category):
    trace = args.output / (label + ".perf.data")
    counts = Counter()
    samples = 0
    details = []
    weight = 0
    begin,end = (row[k] for k in ("update_start_ns","update_end_ns"))
    process = subprocess.Popen(["perf", "script", "--ns", "-i", str(trace)],
                               stdout=subprocess.PIPE, universal_newlines=True, errors="replace")
    for line in process.stdout:
        if line[0:1].isspace() and line.strip():
            if weight:
                details.append(line.strip())
            continue
        if weight:
            counts[classifier(details)] += weight
            samples += 1
        weight, details = 0, []
        sample = SAMPLE.search(line)
        if sample:
            second,nanos,period = map(int,sample.groups())
            if begin <= second*10**9+nanos <= end:
                weight = period
    if weight:
        counts[classifier(details)] += weight
        samples += 1
    if process.wait() or not samples:
        raise RuntimeError("no timed perf cycle samples: " + label)
    return dict(samples=samples, weighted_cycles=dict(counts))


def get_update(out, label, op="insert", n=POINTS, batches=1):
    return records(out / (label + ".jsonl"), op, n, batches)[0]


def report(args):
    out = args.output
    if not (out / "ssd-complete.json").is_file():
        raise RuntimeError("NVMe3 queue did not finish")
    lines = ["# Laion 插入优化第二轮与删除优化第一轮", "",
             "NVMe3 O_DIRECT。插入从相同 100 万点初始图出发，前 2,000 点，8 线程。"
             "小批比较每档三轮，先上盘并静置 10 分钟。", "",
             "| 配置 | 吞吐中位数（范围），点/秒 | PQ 读页/点中位数 | 坐标读页/点中位数 | 拓扑读页/点中位数 |",
             "|---|---:|---:|---:|---:|"]
    for name, _, _ in INSERTS:
        rows = [get_update(out,"insert-{}-r{}".format(name,rep))[0] for rep in (1,2,3)]
        speeds = [r["points_per_s"] for r in rows]
        pg = [statistics.median(r[f+"_read_pages"]/POINTS for r in rows)
              for f in ("pq","coordinates","topology")]
        lines.append("| {} | {:.2f}（{:.2f}–{:.2f}） | {:.1f} | {:.1f} | {:.1f} |".format(
            name, statistics.median(speeds), min(speeds), max(speeds), *pg))
    lines += ["", "## 全 PQ 预载与 BFS 的 CPU 剖析", "",
              "两档都是独立的 2,000 点剖析运行。线程阶段累计时间包含等待，CPU 占比按更新区间内的用户态周期样本加权。"
              "等待时间与 CPU 周期使用各自分母，不能相加。", "",
              "| 配置 | 点/秒 | 候选搜索 ms/点 | 新点剪枝 ms/点 | 反向重剪 ms/点 | 其余反向边处理 ms/点 | 写回墙钟 ms/点 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    profiles = {}
    for label in ("profile-full","profile-bfs"):
        row = get_update(out,label)[0]
        cpu = profile_summary(args,label,row)
        profiles[label] = (row,cpu)
        write(out,label+"-cpu",cpu)
        search, prune, reprune, reverse, flush, _ = insertion_phases([row])
        lines.append("| {} | {:.2f} | {:.3f} | {:.3f} | {:.3f} | {:.3f} | {:.3f} |".format(
            label,row["points_per_s"],*(n*1000/POINTS for n in (search,prune,reprune,reverse,flush))))
    lines += ["", "| 其他原始阶段 | 全预载 ms/点 | BFS ms/点 |", "|---|---:|---:|"]
    for phase, name in ((0,"坐标与 PQ 编码准备"),(3,"新节点拓扑落入批次覆盖层"),(5,"提交与更新入口"),(6,"退出与释放私有对象")):
        lines.append("| {} | {:.3f} | {:.3f} |".format(name, *(r["phase_ns"][phase]/1e6/POINTS for r,_ in profiles.values())))
    lines += ["", "| 跨阶段计时项 | 全预载 ms/点（线程时间占比） | BFS ms/点（线程时间占比） |",
              "|---|---:|---:|"]
    for key,name in (("page_lock_wait_ns","页锁等待"),
                     ("overlay_lock_ns","批次覆盖层锁等待"),
                     ("append_lock_ns","ID 分配锁等待"),
                     ("entry_lock_ns","入口写锁等待"),
                     ("reverse_lock_ns","反向表与度数统计锁等待"),
                     ("pq_table_ns","PQ 距离表"),
                     ("pq_lookup_ns","PQ 查表距离计算"),
                     ("pareto_ns","Pareto 排序"),
                     ("pq_resident_copy_ns","常驻 PQ 页复制")):
        values = ("{:.3f}（{:.1%}）".format(r[key]/1e6/POINTS,r[key]/sum(r["phase_ns"])) for r,_ in profiles.values())
        lines.append("| {} | {} |".format(name," | ".join(values)))
    lines += ["", "| 用户态 CPU 周期 | 全预载 | BFS |", "|---|---:|---:|"]
    categories = sorted({category for _,cpu in profiles.values() for category in cpu["weighted_cycles"]})
    for category in categories:
        ratios = (c["weighted_cycles"].get(category,0)/sum(c["weighted_cycles"].values()) for _,c in profiles.values())
        lines.append("| {} | {:.1%} | {:.1%} |".format(category,*ratios))
    lines += ["", "有效周期样本全预载 {:,}，BFS {:,}。".format(*(c["samples"] for _,c in profiles.values())), ""]
    full,bfs = (r for r,_ in profiles.values())
    lines += [("同次剖析中，全预载相对 BFS 的吞吐变化为 {:+.1%}。每点累计候选搜索时间差 {:+.3f} ms，"
               "批次覆盖层锁等待差 {:+.3f} ms。全预载的常驻 PQ 页复制用时 {:.3f} ms/点。"
               "两档在更新计时内分别提交 {:.1f} 和 {:.1f} 个 PQ 页/点。").format(
                   full["points_per_s"]/bfs["points_per_s"]-1,
                   (full["phase_ns"][1]-bfs["phase_ns"][1])/1e6/POINTS,
                   (full["overlay_lock_ns"]-bfs["overlay_lock_ns"])/1e6/POINTS,
                   full["pq_resident_copy_ns"]/1e6/POINTS,full["pq_read_pages"]/POINTS,bfs["pq_read_pages"]/POINTS),
              "", "## BFS + L_ins=100 排布衰减", "",
              "| 批次 | 累计插入点 | 点/秒 | PQ 读页/点 |", "|---:|---:|---:|---:|"]
    for row in get_update(out,"decay",n=20000,batches=5):
        lines.append("| {batch} | {:,} | {points_per_s:.2f} | {:.2f} |".format(
            row["batch"]*20000,row["pq_read_pages"]/20000,**row))
    lines += ["", "## 静态查询", "",
              "五个 α，8 查询线程，无共享 PQ 缓存。同批上盘、倒序测量、三轮交替。按当轮实测 95% ID Recall@10 括点内插。", "",
              "| α | ID 排序 / BFS 延迟 ms | ID 排序 / BFS PQ 读页/查询 |", "|---:|---:|---:|"]
    static = json.loads((out/"query-results.json").read_text())
    for a in map(str,ALPHAS):
        rows = [[static["query-{}-r{}".format(arm,i)][a] for i in (1,2,3)] for arm in ("id","bfs")]
        if any(r["bracket"] is None for arm in rows for r in arm):
            lines.append("| {} | 未夹住 | 未夹住 |".format(a))
            continue
        latency = [statistics.median(r["mean_us"] for r in arm)/1000 for arm in rows]
        pages = [statistics.median(r["pq_pages"] for r in arm) for arm in rows]
        lines.append("| {} | {:.3f} / {:.3f} | {:.2f} / {:.2f} |".format(a,*latency,*pages))
    lines += ["", "## 删除 PQ 预筛", "",
              "同一 200 万点初始图和同样的前 2,000 个删除 ID，距离关闭、单线程合并。按两空间 PQ 距离 Pareto 排序。"
              "原 CA-PFR 判层沿用精确距离，预筛之后只对保留的候选读原向量并精确剪枝。", "",
              "| 配置 | 点/秒 | 坐标读页/点 | PQ 读页/点 | 预筛节点数 | 筛掉候选数 |",
              "|---|---:|---:|---:|---:|---:|"]
    for name,_,_ in DELETES:
        row = get_update(out,"delete-"+name,"delete")[0]
        lines.append("| {} | {:.2f} | {:.2f} | {:.2f} | {:,} | {:,} |".format(
            name,row["points_per_s"],row["coordinates_read_pages"]/POINTS,row["pq_read_pages"]/POINTS,
            row["prefilter_rows"],row["prefilter_removed"]))
    lines += ["", "10 万点图从同一初始图删除固定的 100 点，与 200 万实测的删除比例同为 0.1%。"
              "各档共用精确真值和导航器，比较 95% ID Recall@10 下相对同方法无预筛的展开数，五档均须 ≤5%。", "",
              "| 配置 | α=.1 | α=.3 | α=.5 | α=.7 | α=.9 | 质量门槛 |",
              "|---|---:|---:|---:|---:|---:|---|"]
    quality = {arm:json.loads((out/("quality-"+arm)/"results.json").read_text())["metrics"] for arm,_,_ in DELETES}
    gates = {}
    for name,angle,k in DELETES:
        reference = quality["active" if angle else "deg"]
        values = []
        for a in map(str,ALPHAS):
            v,ref = quality[name][a]["expanded"],reference[a]["expanded"]
            values.append(v/ref-1 if v is not None and ref is not None else None)
        passed = all(v is not None and v<=.05 for v in values)
        if k:
            gates[name] = dict(pass_gate=passed, changes=values)
        lines.append("| {} | {} | {} |".format(name,
            " | ".join("{:+.2%}".format(v) if v is not None else "未夹住" for v in values),
            ("通过" if passed else "未通过") if k else "参照"))
    write(out,"delete-quality-gates",gates)
    dest = out/"PQ-UPDATE-ROUND2-REPORT.md"
    dest.write_text("\n".join(lines)+"\n",encoding="utf-8")
    status(args,"COMPLETE",report=str(dest))
    progress(args.experiment,"PQ 更新优化第二轮完成","插入、静态查询及删除预筛实验完成，报告见 " + str(dest) + "。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    phases = dict(smoke=smoke, tune=tune_queries, prepare_quality=prepare_quality, ssd=formal, report=report)
    parser.add_argument("phase",choices=tuple(phases)+("quality",))
    for field in ("output","inputs","experiment","stage","lock","driver","exact"):
        parser.add_argument(field,type=Path)
    parser.add_argument("--arm",choices=[arm for arm,_,_ in DELETES])
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    try:
        if args.phase == "quality":
            some = next((name,angle,k) for name,angle,k in DELETES if name == args.arm)
            evaluate_quality(args,*some)
        else:
            phases[args.phase](args)
    except Exception as error:
        label = args.arm if args.phase=="quality" else args.phase
        write(args.output,"error-"+label,dict(state="STOPPED",error=str(error)))
        progress(args.experiment,"PQ 更新优化第二轮停止 · "+label,str(error))
        raise
