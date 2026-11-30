"""Close the reduced Laion2M update run and measure ACTIVE insertion scaling."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import time

import numpy as np

from nvme_capacity import capacity
from prepare_laion2m import N
from prepare_smoke import digest, matrix, write_matrix
from run_followup_gates import progress
from run_laion2m_updates import DEVICE, stage
from run_smoke import execute, write


FILES = ("topology", "coordinates", "pq")
THREADS = (4, 8, 16, 32)
MIB = 2**20


def log_rows(raw):
    return [json.loads(line) for line in raw.read_bytes().splitlines(keepends=True) if line.endswith(b"\n")]


def records(raw, operation, size, batches, truncated=False):
    if not truncated and not Path(str(raw) + ".meta").is_file():
        raise RuntimeError("missing final metadata: " + str(raw))
    rows = [row for row in log_rows(raw) if row["batch"] <= batches or not truncated]
    updates = [row for row in rows if row["phase"] == operation]
    audits = [row for row in rows if row["phase"] == "audit"]
    expected = list(range(1, batches + 1))
    if (any([row["batch"] for row in group] != expected for group in (updates, audits))
            or any(row["points"] != size for row in updates)
            or (operation == "insert" and any(row["new_zero_indegree"] for row in audits))
            or (operation == "delete" and any("unreachable_live" not in row for row in audits))):
        raise RuntimeError("batch count, workload, or structure audit differs: " + str(raw))
    return updates, audits


def check_layout(inputs, operation, variant):
    folder = inputs / (operation + "-initial")
    frozen = json.loads((folder / "identity.json").read_text())["packed"]
    for entry in (folder / variant).iterdir():
        if digest(entry) != frozen[str(entry.relative_to(folder))]:
            raise RuntimeError("frozen graph identity mismatch: " + str(entry))
    return folder / variant


def cpus(threads):
    if threads < 32:
        return list(range(72, 72 + threads))
    return list(range(72, 96)) + list(range(168, 176))


def measure(args, name, plan, operation, stored, threads):
    out = args.measurements / "performance"
    cfg = cpus(threads if operation == "insert" else 4)
    if operation == "insert":
        records = subprocess.check_output(["lscpu", "-p=CPU,CORE,SOCKET,NODE"], universal_newlines=True)
        mapping = {int(cpu): (int(core), int(socket), int(node))
                   for cpu, core, socket, node in
                   (line.split(",") for line in records.splitlines() if not line.startswith("#"))}
        if any(mapping[cpu][2] != 3 for cpu in cfg) or len({mapping[cpu] for cpu in cfg}) != min(threads, 24):
            raise RuntimeError("unexpected node3 CPU topology")
    raw = out / (name + ".jsonl")
    frozen = check_layout(args.inputs, operation, "on" if stored else "off")
    n = N if operation == "delete" else N // 2
    per_page = 12 if stored else 25
    extent = n + (2000 if operation == "insert" else 0)
    pages = sum((extent + m - 1) // m for m in (2, 64, per_page))
    pivots = sum((args.inputs / "shared" / (space + "_pq_pivots.bin")).stat().st_size for space in ("emb", "loc"))
    image = args.stage / name
    env = dict(os.environ, LC_ALL="C", TZ="America/Los_Angeles", OPENBLAS_NUM_THREADS="1")
    if operation == "insert":
        env.update(OMP_DYNAMIC="FALSE", OMP_PROC_BIND="close",
                   OMP_PLACES=",".join("{" + str(cpu) + "}" for cpu in cfg))
    options = ["--report-delete-indegree"] if operation == "delete" else ["--insert-threads", threads]
    command = ["numactl", "--physcpubind=" + ",".join(map(str, cfg)), "--membind=3", args.driver,
               "--ssd-replay", image, 10, stored, 0, "-", plan, DEVICE, raw, 0, *options]
    with args.lock.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if image.exists():
            raise RuntimeError("measurement staging directory already exists: " + str(image))
        with capacity(args.stage, pages * 8192 + pivots + 64 * MIB, out, name):
            try:
                stage(image, frozen, args.inputs / "shared", n, args.inputs / (operation + "-centers.bin"))
                write(args.measurements, "status", dict(state="PERFORMANCE_SETTLING", case=name, cpus=cfg))
                time.sleep(600)
                write(args.measurements, "status", dict(state="PERFORMANCE_MEASURING", case=name, cpus=cfg))
                execute(out / (name + ".log"), command, env)
            finally:
                if image.is_dir():
                    shutil.rmtree(image)
    return raw


def insertion_phases(rows):
    phases = [sum(row["phase_ns"][i] for row in rows) / 1e9 for i in range(7)]
    reprune = sum(row["reprune_ns"] for row in rows) / 1e9
    return (phases[1], phases[2], reprune, phases[4] - reprune,
            sum(row["insert_flush_ns"] for row in rows) / 1e9, sum(phases[i] for i in (0, 3, 5, 6)))


def delete_report(args):
    out = args.measurements / "performance"
    updates = args.measurements / "updates"
    raw_on = out / "active-delete-stored-2x20000.jsonl"
    off = updates / "delete-20000-0-r1-active.jsonl"
    off_rows, _ = records(off, "delete", 20000, 2, truncated=True)
    prefix = [row for row in log_rows(off) if row["batch"] <= 2]
    (out / "active-delete-recomputed-2x20000.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in prefix), encoding="ascii")
    plan = out / "delete-first-two.txt"
    frozen_order = matrix(args.inputs / "delete-order.bin", "<u4")
    ids_from_plan = updates / "tiered-plans" / "delete-20000-10-full"
    lines = []
    for batch in (1, 2):
        ids = ids_from_plan / "batch-{:03d}-x.bin".format(batch)
        if not np.array_equal(matrix(ids, "<u4"), frozen_order[(batch-1)*20000:batch*20000]):
            raise RuntimeError("deletion IDs differ between comparison arms")
        lines.append("{} delete {} -\n".format(batch, ids))
    plan.write_text("".join(lines), encoding="ascii")
    if not Path(str(raw_on) + ".meta").is_file():
        raw_on = measure(args, "active-delete-stored-2x20000", plan, "delete", 1, 1)
    on_rows, _ = records(raw_on, "delete", 20000, 2)
    trials = [
        ("DEG 插入", records(updates / "insert-20000-0-r1-deg.jsonl", "insert", 20000, 10)[0]),
        ("ACTIVE 插入", records(updates / "insert-20000-0-r1-active.jsonl", "insert", 20000, 10)[0]),
        ("DEG 删除", records(updates / "delete-20000-0-r1-deg.jsonl", "delete", 20000, 10)[0]),
        ("ACTIVE 删除，距离关", off_rows),
        ("ACTIVE 删除，距离开", on_rows),
    ]
    return write_delete_report(args, trials)


def write_delete_report(args, trials):
    lines = ["# Laion 200 万点更新中间报告", "",
             "各组为单线程 NVMe3 O_DIRECT、全局 PQ 缓存 0%。ACTIVE 删点两档使用相同的前 4 万个删除 ID。更新阶段的计时和页数均排除批后结构审计与查询。", "",
             "| 方法 | 批数 | 点数 | 总更新秒数 | 总吞吐（点/秒） | 批速率中位数（点/秒） |",
             "|---|---:|---:|---:|---:|---:|"]
    for name, rows in trials:
        points = sum(r["points"] for r in rows)
        seconds = sum(r["seconds"] for r in rows)
        median = statistics.median(r["points_per_s"] for r in rows)
        lines.append("| {} | {} | {:,} | {:.2f} | {:.2f} | {:.2f} |".format(
            name, len(rows), points, seconds, points/seconds, median))
    lines += ["", "## 阶段耗时", "",
              "| 插入 | 候选搜索 s | 新点剪枝 s | 反向重剪 s | 其余反向边处理 s | 批次写回 s | 其他 s |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for name, rows in trials[:2]:
        lines.append("| {} | {:.2f} | {:.2f} | {:.2f} | {:.2f} | {:.2f} | {:.2f} |".format(name, *insertion_phases(rows)))
    lines += ["", "| 删除 | 规划 s | 剪枝 s | 写回 s | 更新入口 s | 轻/中/重修复节点数 | 轻/中/重修复 s |",
              "|---|---:|---:|---:|---:|---|---|"]
    for name, rows in trials[2:]:
        phases = [sum(r["consolidate_" + k + "_ns"] for r in rows)/1e9 for k in ("plan","prune","write","entry")]
        counts = (" / ".join("{:,}".format(sum(r["repair_rows"][i] for r in rows)) for i in range(3))
                  if name.startswith("ACTIVE") else "单一邻居重连")
        tier_time = (" / ".join("{:.2f}".format(sum(r["repair_ns"][i] for r in rows)/1e9) for i in range(3))
                     if "repair_ns" in rows[0] else "未采集" if name.startswith("ACTIVE") else "见统一规划和剪枝")
        lines.append("| {} | {:.2f} | {:.2f} | {:.2f} | {:.2f} | {} | {} |".format(name, *phases, counts, tier_time))
    lines += ["", "修复档位的秒数含候选收集与剪枝，已经计入规划和剪枝两栏。关闭档旧日志只记录了各档节点数。", "",
              "## 单点提交页数", "",
              "| 方法 | 拓扑读 / 写 | 坐标读 / 写 | PQ 读 / 写 |",
              "|---|---:|---:|---:|"]
    io = {}
    for name, rows in trials:
        points = sum(r["points"] for r in rows)
        io[name] = [sum(r[f + "_" + d + "_pages"] for r in rows)/points for f in FILES for d in ("read","write")]
        lines.append("| {} | {:.2f} / {:.2f} | {:.2f} / {:.2f} | {:.2f} / {:.2f} |".format(name, *io[name]))
    off_name, off = trials[-2]
    on_name, on = trials[-1]
    off_seconds, on_seconds = (sum(r["seconds"] for r in group) for group in (off, on))
    lines += ["", "## ACTIVE 删除边距离开关", "",
              "开启档记录大小从 324 B 增至 644 B，每个 8 KiB 页由 25 条降至 12 条。按相同 4 万删除 ID 比较，开启档吞吐相对变化 {:+.1%}。拓扑读页由 {:.2f} 变为 {:.2f} 页/点，坐标读页由 {:.2f} 变为 {:.2f} 页/点。".format(
                  off_seconds/on_seconds-1, io[off_name][0], io[on_name][0], io[off_name][2], io[on_name][2]), "",
              "## DEG 删除首批诊断", "",
              "完整合并在 DRAM 重放后有 24 个存活节点入度降为零，入口不可达存活点从 2,312 变为 2,311。SSD 首批复现相同计数。DEG 与 ACTIVE 删除均将零入度作为观测指标，其他结构检查仍是停止门槛，插入仍检查新增零入度。"]
    report = args.measurements / "TIER1-REPORT.md"
    report.write_text("\n".join(lines)+"\n", encoding="utf-8")
    progress(args.experiment, "第一档收尾，中间报告完成", "关闭与开启边距离的 ACTIVE 删除各计入前两批。报告见 " + str(report) + "。")
    write(args.measurements, "status", dict(state="PERFORMANCE_TIER1_REPORT_READY", report=str(report)))
    return report


def scaling(args):
    out = args.measurements / "performance"
    if not (args.measurements / "TIER1-REPORT.md").is_file():
        raise RuntimeError("first-tier report must exist before scaling")
    plan = out / "active-insert-first-2000.txt"
    vectors = []
    for axis in ("x", "y"):
        path = out / ("insert-first-2000-" + axis + ".bin")
        write_matrix(path, matrix(args.inputs / ("insert-" + axis + ".bin"), "<f4")[:2000])
        vectors.append(path)
    plan.write_text("1 insert {} {}\n".format(*vectors), encoding="ascii")
    write(out, "scaling-input-identity", dict(executor_sha256=digest(args.driver),
          vectors={v.name:digest(v) for v in vectors}))
    results = []
    for n in THREADS:
        name = "active-insert-2000-t{}".format(n)
        path = out / (name + ".jsonl")
        if not Path(str(path) + ".meta").is_file():
            path = measure(args, name, plan, "insert", 0, n)
        rows, _ = records(path, "insert", 2000, 1)
        if rows[0].get("insert_threads") != n:
            raise RuntimeError("observed worker count differs")
        results.append(rows[0])
    lines = ["# ACTIVE 插入线程扩展", "",
             "每档独立复制同一张 100 万点初始图，插入相同前 2,000 点，NVMe3 O_DIRECT，PQ 缓存 0%，每档一轮。32 线程使用 NUMA3 的 24 个物理核与其中 8 个 SMT 线程。设备读写以块设备计数为准。", "",
             "| 线程 | 点/秒 | 读 / 写 IOPS | 读 / 写 MiB/s | 候选搜索 | 新点剪枝 | 反向重剪 | 其余反向边处理 | 其他 | 批次写回（墙钟） |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for n, row in zip(THREADS, results):
        search, prune, reprune, reverse, flush, other = insertion_phases([row])
        work = search + prune + reprune + reverse + other
        sec = row["seconds"]
        lines.append("| {} | {:.2f} | {:.0f} / {:.0f} | {:.1f} / {:.1f} | {:.1%} | {:.1%} | {:.1%} | {:.1%} | {:.1%} | {:.1%} |".format(
            n, row["points_per_s"], row["device_reads"]/sec, row["device_writes"]/sec,
            row["device_read_bytes"]/sec/MIB, row["device_write_bytes"]/sec/MIB,
            search/work, prune/work, reprune/work, reverse/work, other/work, flush/sec))
    lines.extend(["", "线程阶段占比以累计工作线程时间为分母，含其 I/O 等待。串行批次写回单列，占批次墙钟时间。"])
    report = args.measurements / "ACTIVE-INSERT-SCALING.md"
    report.write_text("\n".join(lines)+"\n", encoding="utf-8")
    progress(args.experiment, "ACTIVE 线程扩展完成", "已测 4、8、16、32 线程，队列停止。报告见 " + str(report) + "。")
    write(args.measurements, "status", dict(state="PERFORMANCE_AMENDMENT_COMPLETE", report=str(report)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("closeout", "scaling"))
    for name in ("measurements", "inputs", "experiment", "stage", "lock", "driver"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    (args.measurements / "performance").mkdir(exist_ok=True)
    try:
        (delete_report if args.phase == "closeout" else scaling)(args)
    except Exception as error:
        write(args.measurements, "status", dict(state="PERFORMANCE_STOPPED", phase=args.phase, reason=str(error)))
        progress(args.experiment, "性能队列停止", str(error))
        raise
