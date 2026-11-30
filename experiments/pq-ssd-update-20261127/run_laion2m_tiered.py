"""Run the approved two-tier Laion update and static query queue."""

import argparse
from collections import namedtuple
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import statistics
import sys
import time

from nvme_capacity import capacity
from prepare_laion2m import N
from prepare_smoke import ALPHAS, digest, matrix, write_matrix
from run_followup_gates import progress
from run_laion2m_updates import ARMS, DEVICE, stage
from run_smoke import execute, write


Case = namedtuple("Case", "tier op method budget size batches rep query kind")
FIRST = (("insert", "deg"), ("insert", "active"), ("delete", "deg"),
         ("delete", "active"), ("delete", "active-with-distances"))
FILES = ("topology", "coordinates", "pq")
ARM = {row[0]: row[1:] for row in ARMS}


def cases():
    tier1 = [Case(1, op, arm, 0, 20000, 10, 1, "full", "main") for op, arm in FIRST]
    tier2 = [Case(2, op, arm, 0, 20000, 1, rep, "alpha05", "repeat")
             for rep in (1, 2, 3) for op, arm in (FIRST if rep != 2 else FIRST[::-1])]
    return tier1, tier2


def case_name(case):
    if case.tier == 1:
        return "{}-20000-0-r1-{}".format(case.op, case.method)
    return "tier2-{}-{}-{}-{}-r{}-{}".format(
        case.kind, case.op, case.size, case.budget, case.rep, case.method)


def query_keys(case):
    if case.query == "full":
        return {(i, .5) for i in range(1, case.batches)} | {(case.batches, a) for a in ALPHAS}
    if case.query == "alpha05":
        return {(1, .5)}
    return {(case.batches, .5)}


def make_plan(source, work, case, depth):
    folder = work / "tiered-plans" / "{}-{}-{}-{}".format(case.op, case.size, case.batches, case.query)
    folder.mkdir(parents=True, exist_ok=True)
    plan = folder / "plan.txt"
    if plan.is_file():
        return plan
    if case.op == "insert":
        x, y = (matrix(source / ("insert-" + axis + ".bin"), "<f4") for axis in ("x", "y"))
    else:
        ids = matrix(source / "delete-order.bin", "<u4")
    expected = query_keys(case)
    lines = []
    for batch in range(1, case.batches + 1):
        start, end = (batch - 1) * case.size, batch * case.size
        a, b = folder / f"batch-{batch:03d}-x.bin", folder / f"batch-{batch:03d}-y.bin"
        if case.op == "insert":
            write_matrix(a, x[start:end])
            write_matrix(b, y[start:end])
        else:
            write_matrix(a, ids[start:end])
            b = "-"
        lines.append(f"{batch} {case.op} {a} {b}")
        for alpha in ALPHAS[::-1]:
            if (batch, alpha) in expected:
                q = source / "ground-truth" / f"{case.op}-{end:06d}"
                if not (q / f"gt-{alpha}.bin").is_file():
                    raise RuntimeError("missing checkpoint ground truth: " + str(q))
                lines.append(f"{batch} query {q} {depth[str(alpha)]} {alpha}")
    tmp = plan.with_suffix(".part")
    tmp.write_text("\n".join(lines) + "\n", encoding="ascii")
    tmp.replace(plan)
    return plan


def read_trial(file, case):
    if not Path(str(file) + ".meta").is_file():
        raise RuntimeError("trial has no final metadata: " + str(file))
    rows = [json.loads(line) for line in file.read_text().splitlines()]
    updates = [row for row in rows if row["phase"] == case.op]
    audits = [row for row in rows if row["phase"] == "audit"]
    queries = [row for row in rows if row["phase"] == "query"]
    ids = list(range(1, case.batches + 1))
    if ([row["batch"] for row in updates] != ids or [row["batch"] for row in audits] != ids
            or any(row["points"] != case.size for row in updates)
            or (case.op == "insert" and any(row["new_zero_indegree"] != 0 for row in audits))
            or (case.op == "delete" and any(
                type(row.get("new_zero_indegree")) is not int
                or type(row.get("unreachable_live")) is not int
                or not 0 <= row["new_zero_indegree"] <= N - case.size * row["batch"]
                or not 0 <= row["unreachable_live"] <= N - case.size * row["batch"]
                for row in audits))
            or len(queries) != len(query_keys(case))
            or {(r["batch"], r["alpha"]) for r in queries} != query_keys(case)):
        raise RuntimeError("trial does not satisfy the frozen workload or audit: " + str(file))
    return updates, queries


def proc_identity(pid):
    root = Path("/proc") / str(pid)
    try:
        fields = (root / "stat").read_text().rsplit(") ", 1)[1].split()
        argv = (root / "cmdline").read_bytes().split(b"\0")
    except FileNotFoundError:
        return None
    return dict(start=int(fields[19]), state=fields[0], argv=argv,
                exit_code=int(fields[49]) if len(fields) > 49 else None)


def handoff(args, active):
    """Wait for the live worker without touching the original index or its lock."""
    h = json.loads(args.handoff.read_text())
    work = args.output / "updates"
    active_raw = work / (case_name(active) + ".jsonl")
    write(args.output, "status", dict(state="WAITING_FOR_ACTIVE_INSERT_HANDOFF", worker=h["worker"]))
    while True:
        current = proc_identity(h["worker"])
        if current is None or current["start"] != h["worker_start"]:
            break
        if current["state"] == "Z":
            if current["exit_code"] != 0:
                raise RuntimeError("original ACTIVE worker exited unsuccessfully")
            break
        time.sleep(15)
    rows, _ = read_trial(active_raw, active)
    for role in ("planner", "outer"):
        current = proc_identity(h[role])
        if current is None or current["start"] != h[role + "_start"]:
            raise RuntimeError("legacy dispatch process identity changed: " + role)
        name = b"run_laion2m_updates.py" if role == "planner" else b"run_laion2m.py"
        if not any(arg.endswith(name) for arg in current["argv"]):
            raise RuntimeError("unexpected legacy dispatch command: " + role)
        if role == "planner" and current["state"] != "T":
            raise RuntimeError("legacy planner must remain paused during handoff")
    # The worker finished and produced its metadata. Retire only the old
    # dispatch processes so the original NVMe3 lock can be obtained again.
    for role in ("outer", "planner"):
        os.kill(h[role], signal.SIGKILL)
    with args.lock.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        preserve_snapshot(work, args.stage / case_name(active), active_raw, active.op)
    progress(args.experiment, "采用已完成的 ACTIVE 插入", "原 1% ACTIVE 插入完整通过 {} 批结构检查，保留原始结果和末图。".format(len(rows)))
    write(work, "status", dict(state="ACTIVE_INSERT_REUSED", trial=case_name(active)))


def preserve_snapshot(work, image, raw, operation):
    target = work / (operation + "-updated")
    tmp = target.with_name(target.name + ".partial")
    shutil.copytree(image, tmp)
    for original in image.iterdir():
        if original.is_file() and digest(original) != digest(tmp / original.name):
            raise RuntimeError("copied snapshot digest mismatch: " + str(original))
    meta = Path(str(raw) + ".meta")
    shutil.copyfile(meta, tmp / "index.meta")
    if digest(meta) != digest(tmp / "index.meta"):
        raise RuntimeError("copied snapshot metadata digest mismatch")
    tmp.rename(target)
    shutil.rmtree(image)


def run_case(args, case, depth, env):
    work, source = args.output / "updates", args.inputs
    name = case_name(case)
    saved = work / (name + ".jsonl")
    if saved.is_file():
        result = read_trial(saved, case)
        if case.tier == 1 and case.method == "active" and not (work / (case.op + "-updated")).exists():
            raise RuntimeError("missing snapshot for completed ACTIVE trial " + name)
        return result
    plan = make_plan(source, work, case, depth[case.op])
    n = N // 2 if case.op == "insert" else N
    angle, stored, variant = ARM[case.method]
    layout = source / (case.op + "-initial") / variant
    frozen = json.loads((layout.parent / "identity.json").read_text())["packed"]
    for file in layout.iterdir():
        if digest(file) != frozen[str(file.relative_to(layout.parent))]:
            raise RuntimeError("frozen topology identity mismatch")
    write(work, "status", dict(state="MEASURING_TIERED_UPDATES", tier=case.tier, trial=name))
    image = args.stage / name
    rank = work / ("rank-" + case.op + ".u32") if case.budget else "-"
    with args.lock.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if image.exists():
            raise RuntimeError("update staging directory already exists: " + str(image))
        total = n + (case.size * case.batches if case.op == "insert" else 0)
        topo = 12 if stored else 25
        pages = sum((total + per_page - 1) // per_page for per_page in (2, 64, topo))
        projected = (pages + 1) * 8192 + sum(
            (source / "shared" / (axis + "_pq_pivots.bin")).stat().st_size for axis in ("emb", "loc")) + 64 * 2**20
        with capacity(args.stage, projected, work, name):
            try:
                stage(image, layout, source / "shared", n, source / (case.op + "-centers.bin"))
                time.sleep(600)
                driver = args.delete_driver if case.op == "delete" else args.update_driver
                command = ["numactl", "--physcpubind=72-75", "--membind=3", driver,
                           "--ssd-replay", image, angle, stored, case.budget, rank, plan, DEVICE, saved, 10]
                if case.op == "delete" and args.report_delete_indegree:
                    command.append("--report-delete-indegree")
                execute(work / (name + ".log"), command, env)
                updates, queries = read_trial(saved, case)
                if case.tier == 1 and case.method == "active":
                    preserve_snapshot(work, image, saved, case.op)
            except Exception:
                if image.is_dir():
                    failed = work / (name + "-failed-image")
                    if failed.exists():
                        failed = work / (name + "-failed-image-" + str(int(time.time() * 1000000)))
                    shutil.copytree(image, failed)
                raise
            finally:
                if image.is_dir():
                    shutil.rmtree(image)
    seconds = sum(row["seconds"] for row in updates)
    audit_result = "删除批次已记录新增零入度与入口不可达。" if case.op == "delete" else "插入批次均无新增零入度。"
    progress(args.experiment, "第 {} 档 · {}".format(case.tier, name),
             "{} 批结构检查通过。更新阶段合计 {:.1f} 分钟，{} 点/秒。{}".format(
                 case.batches, seconds / 60, round(case.size * case.batches / seconds, 2), audit_result))
    return updates, queries


def phase_components(operation, rows):
    def total(key):
        return sum(row[key] for row in rows) / 1e9
    if operation == "insert":
        labels = ("准备坐标/PQ", "搜索候选", "正向剪枝", "写新节点", "维护反向边", "提交入口", "清理")
        result = {name: sum(row["phase_ns"][i] for row in rows) / 1e9 for i, name in enumerate(labels)}
        result["批次写回"] = total("insert_flush_ns")
    else:
        result = {name: total("consolidate_" + key + "_ns") for name, key in
                  (("规划", "plan"), ("剪枝", "prune"), ("写回", "write"), ("更新入口", "entry"))}
    return result


def stage1_report(args, first, follow, static):
    work = args.output / "updates"
    reference = {}
    lines = ["# Laion 200 万第一档实测", "", "每组单线程更新 10 批，每批 2 万点，使用零全局 PQ 缓存。静态布局对照使用 4 个查询线程。",
             "", "| 操作 | 方法 | 更新合计秒 | 整轮点/秒 | 批中位点/秒 |",
             "|---|---|---:|---:|---:|"]
    for case in first:
        key = case_name(case)
        rows, query = read_trial(work / (key + ".jsonl"), case)
        elapsed = sum(row["seconds"] for row in rows)
        reference[case.op, case.method] = rows
        lines.append("| {} | {} | {:.1f} | {:.2f} | {:.2f} |".format(
            case.op, case.method, elapsed, case.size * case.batches / elapsed,
            statistics.median(r["points_per_s"] for r in rows)))
    lines.extend(["", "## 阶段耗时与读写页", "",
                  "阶段时间为更新计时内的累计秒数。每类读写页按程序提交统计，设备计数单列。"])
    for case in first:
        rows = reference[case.op, case.method]
        lines += ["", "### {} · {}".format(case.op, case.method), "",
                  "| 阶段 | 秒 |", "|---|---:|"]
        lines += ["| {} | {:.2f} |".format(k, v) for k, v in phase_components(case.op, rows).items()]
        lines += ["", "剪枝与区间计算合计 {:.2f} 秒，已计入对应剪枝或反向边维护阶段。".format(
            sum(row["interval_ns"] for row in rows) / 1e9)]
        lines += ["", "| 文件 | 读页 | 写页 |", "|---|---:|---:|"]
        for f in FILES:
            lines.append("| {} | {:,} | {:,} |".format(f, sum(x[f + "_read_pages"] for x in rows),
                         sum(x[f + "_write_pages"] for x in rows)))
        lines += ["", "设备读 {:,} B，写 {:,} B。".format(
            sum(x["device_read_bytes"] for x in rows), sum(x["device_write_bytes"] for x in rows))]
        _, queries = read_trial(work / (case_name(case) + ".jsonl"), case)
        lines += ["", "| 批次 | α | ID Recall@10 | 平均延迟 ms | P99 ms |", "|---:|---:|---:|---:|---:|"]
        lines += ["| {} | {:.1f} | {:.2%} | {:.3f} | {:.3f} |".format(
            q["batch"], q["alpha"], q["recall"], q["mean_us"]/1000, q["p99_us"]/1000) for q in queries]
        if case.op == "delete":
            raw = work / (case_name(case) + ".jsonl")
            audits = (row for row in map(json.loads, raw.read_text().splitlines()) if row["phase"] == "audit")
            lines += ["", "| 批次 | 新增零入度 | 入口不可达存活点 |", "|---:|---:|---:|"]
            lines += ["| {batch} | {new_zero_indegree:,} | {unreachable_live:,} |".format(**row) for row in audits]
    lines += ["", "## 静态布局", ""]
    for folder in static:
        result = json.loads((folder / "results.json").read_text())
        lines += ["### " + folder.name, "", "| PQ 缓存 | α | ID 召回 | 解耦 ms | 耦合 ms | 解耦读页 | 耦合读页 |",
                  "|---:|---:|---:|---:|---:|---:|---:|"]
        for budget in (0, 5, 20):
            for alpha in ALPHAS:
                for target in (.90, .95):
                    suffix = "{}:{}:{}".format(budget, alpha, target)
                    left, right = (result["medians"][prefix + ":" + suffix] for prefix in ("split", "coupled"))
                    lines.append("| {}% | {:.1f} | {:.0%} | {:.3f} | {:.3f} | {:.2f} | {:.2f} |".format(
                        budget, alpha, target, left["latency_us"]/1000, right["latency_us"]/1000,
                        left["total_pages"], right["total_pages"]))
        lines.append("")
    projection = sum(600 + reference[case.op, case.method][0]["seconds"] for case in follow)
    estimate = "首批重复共 {} 组。按第一档首批实测与每组 10 分钟静置外推约 {:.1f} 小时，另计拷贝、审计与查询。".format(
        len(follow), projection / 3600)
    lines += ["## 首批重复预计耗时", "", estimate]
    (args.output / "TIER1-REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    progress(args.experiment, "第一档完成，进入首批重复", estimate + " 中间报告为 " + str(args.output / "TIER1-REPORT.md") + "。")


def static_cases(args, env):
    work = args.output / "updates"
    script = Path(__file__).with_name("run_laion2m_static.py")
    completed = []
    for op in ("insert", "delete"):
        for step in ("000000", "200000"):
            phase = "initial" if step == "000000" else "updated"
            tag = f"static-{op}-{phase}"
            folder = args.output / tag
            completed.append(folder)
            if (folder / "results.json").is_file():
                continue
            folder.mkdir(exist_ok=True)
            snapshot = work / ("tune-" + op if phase == "initial" else op + "-updated")
            write(args.output, "status", dict(state="MEASURING_TIER1_STATIC", arm=tag))
            execute(args.output / (tag + ".log"), [sys.executable, script, folder, snapshot,
                    args.inputs / "tune-truth" / (op + "-" + step),
                    args.inputs / "ground-truth" / (op + "-" + step),
                    args.stage, args.lock, work / ("rank-" + op + ".u32"), args.packer,
                    args.static_driver, args.experiment, args.monitor, args.numa_guard, "--tiered-capacity"], env)
    return completed


def stage2_report(args, second):
    work = args.output / "updates"
    repeats = {}
    lines = ["# Laion 200 万首批重复", ""]
    for case in second:
        rows, queries = read_trial(work / (case_name(case) + ".jsonl"), case)
        throughput = case.size * case.batches / sum(row["seconds"] for row in rows)
        final = next(q for q in queries if q["batch"] == case.batches and q["alpha"] == .5)
        audits = (row for row in map(json.loads, (work / (case_name(case) + ".jsonl")).read_text().splitlines())
                  if row["phase"] == "audit")
        quality = next(audits)
        repeats.setdefault((case.op, case.method), []).append(
            (throughput, final["mean_us"] / 1000, final["recall"],
             quality["new_zero_indegree"], quality.get("unreachable_live")))
    lines += ["", "## 第 1 批三次重复", "",
              "| 操作 | 方法 | 吞吐中位数与范围（点/秒） | 平均延迟中位数与范围（ms） | 召回范围 | 新增零入度（三轮） | 入口不可达存活点（三轮） |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for (operation, method), values in repeats.items():
        speed, latency, recall, zero, unreachable = zip(*values)
        lines.append("| {} | {} | {:.2f}（{:.2f}–{:.2f}） | {:.3f}（{:.3f}–{:.3f}） | {:.2%}–{:.2%} | {} | {} |".format(
            operation, method, statistics.median(speed), min(speed), max(speed),
            statistics.median(latency), min(latency), max(latency), min(recall), max(recall),
            " / ".join(map(str, zero)), " / ".join(map(str, unreachable)) if operation == "delete" else "不适用"))
    (args.output / "TIER2-REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args):
    out = args.output
    first, second = cases()
    old = json.loads((out / "run-identity.json").read_text())
    if digest(args.update_driver) != old["update_driver_sha256"] or digest(args.static_driver) != old["static_driver_sha256"]:
        raise RuntimeError("executor identity changed since the adopted runs")
    amendment = json.loads((out / "delete-amendment-identity.json").read_text())
    if digest(args.delete_driver) != amendment["delete_driver_sha256"]:
        raise RuntimeError("delete executor identity changed after diagnosis")
    args.report_delete_indegree = amendment["new_zero_indegree"] > 0
    env = dict(os.environ, LC_ALL="C", TZ="America/Los_Angeles", OPENBLAS_NUM_THREADS="1",
               LD_LIBRARY_PATH="/opt/gcc-11.4/lib64:/mnt/nvme2/wz/disk/local/openblas/lib")
    depth = json.loads((out / "updates/fixed-query-L.json").read_text())
    if not (out / "updates/insert-updated").exists():
        handoff(args, first[1])
    write(out, "status", dict(state="MEASURING_TIER1_UPDATES"))
    for case in first:
        run_case(args, case, depth, env)
    static = static_cases(args, env)
    stage1_report(args, first, second, static)
    for case in second:
        write(out, "status", dict(state="MEASURING_TIER2", trial=case_name(case)))
        run_case(args, case, depth, env)
    stage2_report(args, second)
    write(out, "status", dict(state="TIER1_AND_FIRST_BATCH_REPEATS_COMPLETE"))
    progress(args.experiment, "首批重复完成", "第一档与各配置首批三轮重复结束，队列停止。")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("output", "inputs", "experiment", "stage", "lock", "update_driver", "static_driver",
                 "packer", "monitor", "numa_guard", "handoff"):
        p.add_argument(name, type=Path)
    p.add_argument("--handoff-only", action="store_true")
    p.add_argument("--delete-driver", type=Path)
    args = p.parse_args()
    try:
        if args.handoff_only:
            handoff(args, cases()[0][1])
            write(args.output, "status", dict(state="TIERED_HANDOFF_COMPLETE"))
        else:
            run(args)
    except Exception as error:
        write(args.output, "status", dict(state="STOPPED_TIERED_NVME3", reason=str(error)))
        progress(args.experiment, "分档 NVMe3 队列停止", str(error))
        raise
