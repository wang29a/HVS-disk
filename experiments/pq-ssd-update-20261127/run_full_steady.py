"""Run and report the 50-round Laion quality comparison on NUMA2."""

import argparse
import csv
import os
from pathlib import Path
import shutil
import struct
import subprocess
import time

import numpy as np

from prepare_full_steady import (
    ALPHAS, BASE, BATCH, CAMPAIGN, FROZEN, ROUNDS, UNIVERSE, WEIGH_ALL, load, verify,
)
from prepare_smoke import digest, matrix, write_matrix
from run_smoke import execute, write
from run_steady_quality import (
    BIND, DEPTH_CHECKPOINTS, FIXTURE, METHODS, csv_write, matched, pilot, query_steps,
    rows, run_driver, state,
)

CAPACITY = BASE + BATCH * ROUNDS
DRIVER_IDENTITY = Path("/mnt/pmem0/wz-pq-laion-interval-precision-20261201/compatibility-gate.json")


def check_storage(args):
    if shutil.disk_usage(args.work.parent).free < 110 * 2**30:
        raise RuntimeError("PMEM has less than 110 GiB for reference packaging and archive")
    for path in (args.output, args.ram, args.work.parent, args.driver, args.small):
        if Path("/mnt/nvme3") in path.resolve(strict=True).parents:
            raise RuntimeError("unexpected NVMe3 path: " + str(path))
    for path in FIXTURE.glob("**/*"):
        if Path("/mnt/nvme3") in path.resolve(strict=True).parents:
            raise RuntimeError("preflight fixture would access NVMe3: " + str(path))


def check_inputs(args):
    frozen = load(args.ram / "input-identity.json")
    trace = load(args.ram / "trajectory.json")
    for name, expected in dict(frozen["truth_and_inserts"], **trace["sha256"]).items():
        verify(args.ram / name, expected)
    initial = args.ram / "initial"
    for name, sha in load(CAMPAIGN / "inputs/initial/identity.json")["hashes"].items():
        if name != "pack.log":
            verify(initial / name, sha)
    verify(initial / "coordinates.pages", frozen["initial_coordinates"])
    driver = verify(args.driver, load(DRIVER_IDENTITY)["driver"])
    builder = verify(FROZEN / "bin/build-B",
                     load(FROZEN / "protocol/builder-identity.json")["binaries"]["B"]["binary"])
    packer = CAMPAIGN / "pack-full-merge2"
    write(args.output, "manifest", dict(
        driver=digest(driver), builder=digest(builder), packer=digest(packer),
        initial_graph=frozen["initial_graph"], cpu_binding="NUMA2 physical CPUs 56-63",
        trajectory=digest(args.ram / "trajectory.json"), input_identity=digest(args.ram / "input-identity.json"),
        comparison="4 KiB logical PQ pages, Merge-2 filtering", initial_points=BASE, capacity=CAPACITY))
    return initial, builder, packer


def check_replay(data, method):
    audits = [r for r in data if r["phase"] == "quality_audit"]
    expected_rounds = [50] if method == "Rebuilt" else list(range(0, ROUNDS + 1, 5))
    if [r["batch"] for r in audits] != expected_rounds:
        raise RuntimeError("missing expected quality audit: " + method)
    for row in audits:
        step = row["batch"]
        expected = BASE if method == "Rebuilt" else BASE + step*BATCH
        if (row["live"] != BASE or row["allocated"] != expected or
                row["incoming_checked"] != (method == "G3-final") or
                not 0 <= row["interval_width_sum"] <= 100*row["edges"]):
            raise RuntimeError("failed quality audit: {} round {}".format(method, step))
    if method == "Rebuilt":
        return
    for stage in ("insert", "delete"):
        events = [r for r in data if r["phase"] == "zero_delta" and r["op"] == stage]
        if [r["batch"] for r in events] != list(range(1, ROUNDS+1)):
            raise RuntimeError("incomplete {} zero-degree audit".format(method))
        if stage == "insert" and any(r["new_zero_indegree"] for r in events):
            raise RuntimeError("insertion caused a new zero indegree")
    for phase in ("refresh", "repack"):
        events = [r["batch"] for r in data if r["phase"] == phase]
        expected = list(range(5, ROUNDS+1, 5)) if method == "G3-final" else []
        if events != expected:
            raise RuntimeError("incomplete {} {} schedule".format(method, phase))


def build_plan(args, method):
    plan = ["0 audit {} -".format(BASE), *query_steps(args.ram, 0)]
    for step in range(1, ROUNDS+1):
        x, y, delete = (args.ram / "{}-{:02d}.bin".format(name, step) for name in ("x", "y", "delete"))
        plan += ["{} insert {} {}".format(step, x, y), "{} delete {} -".format(step, delete)]
        if step % 5 == 0:
            if method == "G3-final":
                plan += ["{} refresh 3 -".format(step), "{} repack - -".format(step)]
            plan += ["{} audit {} -".format(step, BASE), *query_steps(args.ram, step)]
    return plan


def rebuild(args, initial, snapshot, builder, packer):
    state(args, "REBUILD_PREP")
    root = args.work / "rebuild"
    root.mkdir()
    live = matrix(args.ram / "final-live-tags.bin", "<u4").ravel()
    source = matrix(args.ram / "tag-to-ln-row.bin", "<u4").ravel()
    coords = np.memmap(FROZEN / "shared/xy.pages", mode="r", dtype="<f4", shape=(UNIVERSE, 1024))
    reference = root / "image"
    reference.mkdir()
    with (root / "x.bin").open("xb") as x, (root / "y.bin").open("xb") as y, \
            (reference / "coordinates.pages").open("xb") as xy:
        for stream in (x, y):
            stream.write(struct.pack("<II", BASE, 512))
        sums = np.zeros(1024, dtype="f8")
        for start in range(0, BASE, 16384):
            part = coords[source[live[start:start+16384]]]
            sums += part.sum(axis=0, dtype="f8")
            part.tofile(xy)
            np.ascontiguousarray(part[:, :512]).tofile(x)
            np.ascontiguousarray(part[:, 512:]).tofile(y)
        if BASE % 2:
            xy.write(bytes(4096))
    write_matrix(reference / "centers.bin", (sums / BASE).astype("<f4").reshape(1, -1))
    for axis in ("emb", "loc"):
        name = axis + "_pq_pivots.bin"
        (reference / name).symlink_to((initial / name).resolve(strict=True))

    raw = root / "float"
    raw.mkdir()
    env = dict(os.environ, HVS_SOURCE_ONLY="1", HVS_FULL_ONLY="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    state(args, "REBUILDING")
    execute(args.output / "rebuild-construct.log", ["/usr/bin/time", "-v", "-o", args.output / "rebuild-time.log",
        *BIND, builder, "dual", root / "x.bin", root / "y.bin", BASE, 512, 512, 8, raw], env)
    stats = load(raw / "reverse-insert-stats.json")
    if stats["reverse_always_prune"] != 1 or not stats["B_reprunes"] == stats["reverse_targets"] > 0:
        raise RuntimeError("rebuild did not use the frozen B policy")
    execute(args.output / "rebuild-pack.log", BIND + [packer, raw / "float-graph.bin", raw / "full.meta",
            reference / "graph.pages", reference / "index.meta"], env)
    if struct.unpack_from("<5I", (reference / "index.meta").read_bytes()) != (BASE, 512, 512, 40, 2):
        raise RuntimeError("rebuilt graph geometry differs from the initial graph")

    tags = np.fromfile(snapshot / "tags.u64", dtype="<u8")
    positions = np.fromfile(snapshot / "positions.u32", dtype="<u4")
    codes = np.memmap(snapshot / "pq.pages", mode="r", dtype="u1").reshape(-1, 128)
    if (len(tags) != CAPACITY or len(positions) != CAPACITY or len(np.unique(tags)) != CAPACITY or
            tags.max() >= CAPACITY or positions.max() >= len(codes) or len(np.unique(positions)) != CAPACITY):
        raise RuntimeError("G3 final PQ tag/position mapping is not a bijection")
    position_of_tag = np.empty(CAPACITY, dtype="<u4")
    position_of_tag[tags] = positions
    with (reference / "pq.pages").open("xb") as stream:
        for start in range(0, BASE, 16384):
            codes[position_of_tag[live[start:start+16384]]].tofile(stream)
        stream.write(bytes((-BASE) % 32 * 128))
    np.asarray(live, dtype="<u8").tofile(reference / "tags.u64")
    np.arange(BASE, dtype="<u4").tofile(reference / "positions.u32")
    write(args.output, "rebuild-identity", dict(
        constructor=digest(builder), edges=digest(reference / "graph.pages"), tags=digest(reference / "tags.u64"),
        reverse_insert_stats=stats, reused_initial_codebook=True))
    state(args, "REBUILD_QUERY")
    return run_driver(args, "Rebuilt", reference, ["50 repack - -", "50 audit {} -".format(BASE),
                                                  *query_steps(args.ram, 50)], BASE)


def aggregate(data):
    quality, scans, timings = [], [], []
    for method, events in data.items():
        steps = [50] if method == "Rebuilt" else range(0, ROUNDS+1, 5)
        for step in steps:
            audit, = [r for r in events if r["phase"] == "quality_audit" and r["batch"] == step]
            measured = [r for r in events if r["phase"] == "query" and r["batch"] == step]
            fixed, = [r for r in measured if r["alpha"] == 0.5 and r["L"] == 100 and
                      "minimum_legal_depth" not in r]
            new_zero = sum(r["new_zero_indegree"] for r in events if r["phase"] == "zero_delta" and
                           r["op"] == "delete" and step-5 < r["batch"] <= step)
            quality.append(dict(method=method, round=step, recall_L100=fixed["recall"],
                unreachable=audit["unreachable_live"], zero_live=audit["zero_indegree_live"],
                new_zero_delete_5rounds=new_zero if method != "Rebuilt" else None, stale_edges=audit["stale_edges"],
                mean_out_degree=audit["edges"]/audit["live"],
                mean_width=audit["interval_width_sum"]/audit["edges"]/100, incoming_checked=audit["incoming_checked"]))
            if step in DEPTH_CHECKPOINTS:
                for alpha in ALPHAS if step in WEIGH_ALL else (0.5,):
                    sweep = [r for r in measured if r["alpha"] == alpha and "minimum_legal_depth" in r]
                    scans.append(dict(method=method, round=step, alpha=alpha, **matched(sweep)))
        for row in events:
            phase = row["phase"]
            if phase in ("insert", "delete", "refresh", "repack") and method != "Rebuilt":
                timings.append(dict(method=method, round=row["batch"], phase=phase,
                                    seconds=row.get("seconds", row.get("backlink_refresh_ns", 0)/1e9)))
    return quality, scans, timings


def scan_table(scans):
    table = ["| 图 | 轮次 | α | 95% 召回 L | PQ 逻辑页/查询 | 比末轮重建 |",
             "|---|---:|---:|---:|---:|---:|"]
    lookup = {r["alpha"]: r["pq_pages"] for r in scans if r["method"] == "Rebuilt"}
    for r in scans:
        step, method, alpha = r["round"], r["method"], r["alpha"]
        if step not in WEIGH_ALL:
            continue
        depth = ("{:.2f}".format(r["l95"]) if r["l95"] is not None
                 else "未达到（实测最高 {:.2%}）".format(r["recall_max"]))
        if r["method_95"] == "minimum_reached":
            depth += "（最小合法 L，实测 {:.2%}）".format(r["recall_at_minimum"])
        pages = "—" if r["pq_pages"] is None else "{:.2f}".format(r["pq_pages"])
        delta = ("{:+.2%}".format(r["pq_pages"]/lookup[alpha]-1) if
                 step == ROUNDS and method != "Rebuilt" and r["pq_pages"] is not None and lookup[alpha] else "—")
        table.append("| {} | {} | {} | {} | {} | {} |".format(method, step, alpha, depth, pages, delta))
    return table


def comparison(scans, quality, args):
    def value(method, step, alpha):
        return next((r["pq_pages"] for r in scans if (r["method"], r["round"], r["alpha"]) ==
                     (method, step, alpha)), None)

    table = ["| α | 首次观察到 G3 读页低于 G1 的轮次 | 第 50 轮 G3 相对 G1 |",
             "|---|---:|---:|"]
    for a in ALPHAS:
        available = range(0, ROUNDS+1) if a == 0.5 else sorted(WEIGH_ALL)
        first = next((step for step in available if
                      value("G1", step, a) is not None and value("G3-final", step, a) is not None and
                      value("G3-final", step, a) < value("G1", step, a)), "未观察到")
        old, new = (value(method, ROUNDS, a) for method in METHODS)
        delta = "{:+.2%}".format(new/old-1) if old and new is not None else "—"
        table.append("| {} | {} | {} |".format(a, first, delta))

    with (args.small / "matched95.csv").open() as stream:
        small = list(csv.DictReader(stream))
    with (args.small / "quality.csv").open() as stream:
        small_quality = list(csv.DictReader(stream))
    small_trace = load(args.small / "trajectory.json")
    small_replaced = 1 - small_trace["initial_points_still_live"]/small_trace["initial"]
    lines = ["## 与 200 万 50 轮对照", "",
             "200 万组的新增向量来自互不重复的 LN 原始行，末轮有 {:.2%} 的初始 ID 及其向量缺席。"
             "千万组的 FIFO 回库把新 ID 的周转率与初始向量的缺席率分开，同一轮数代表不同的向量集合变化。".format(
                 small_replaced), "",
             "| 规模 | 图 | 末轮 PQ 读页相对重建，α=0.1/0.3/0.5/0.7/0.9 | 不可达节点起点 → 末轮 |",
             "|---|---|---|---|"]
    for scale, rates, structures in (("200 万", small, small_quality), ("千万", scans, quality)):
        final = [r for r in rates if int(r["round"]) == ROUNDS]
        ref = {float(r["alpha"]): r["pq_pages"] for r in final if r["method"] == "Rebuilt"}
        for method in METHODS:
            pages = {float(r["alpha"]): r["pq_pages"] for r in final if r["method"] == method}
            cells = ["{:+.1%}".format(float(pages[a])/float(ref[a])-1) if pages[a] not in ("", None)
                     and ref[a] not in ("", None) else "—" for a in ALPHAS]
            unreachable = {int(r["round"]): int(r["unreachable"]) for r in structures if r["method"] == method}
            lines.append("| {} | {} | {} | {:,} → {:,} |".format(
                scale, method, " / ".join(cells), unreachable[0], unreachable[ROUNDS]))
    return table, lines


def report(args, data):
    quality, scans, timings = aggregate(data)
    csv_write(args.output / "quality.csv", quality)
    csv_write(args.output / "matched95.csv", scans)
    csv_write(args.output / "dram-time-reference.csv", timings)
    subprocess.run(["Rscript", str(Path(__file__).with_name("plot_full_steady.R")), str(args.output)], check=True)
    trace = load(args.ram / "trajectory.json")
    initial_replaced = 1 - trace["initial_points_still_live"]/BASE
    original_absent = trace["initial_source_rows_absent"]/BASE
    rebuilt = next(r for r in quality if r["method"] == "Rebuilt")
    crossovers, previous = comparison(scans, quality, args)
    lines = ["# 千万 Laion 持续更新图质量", "",
             "在 10,142,155 点初始 B 图上完成 50 轮，每组累计插入、删除各 500 万点。"
             "末轮 {:.2%} 的初始 ID 被替换，{:.2%} 的初始向量行最终缺席。".format(initial_replaced, original_absent),
             "全程使用 NUMA2、DRAM、4 KiB PQ。五个权重均使用冻结的 500 条报告查询和当前存活点真值。", "",
             "## 匹配召回", "",
             *scan_table(scans), "", "## G3 相对 G1 的 PQ 逻辑读页", "",
             "首次领先只按实际检查点报告。", "", *crossovers, "", *previous, "",
             "## 末图结构", "",
             "重建图不可达存活点 {:,}，零入度存活点 {:,}，平均出度 {:.2f}，平均区间宽度 {:.2%}。".format(
                 rebuilt["unreachable"], rebuilt["zero_live"], rebuilt["mean_out_degree"], rebuilt["mean_width"]),
             "每 5 轮原始结构指标见 quality.csv，测得的全部 95% 召回点见 matched95.csv，"
             "DRAM 时间仅见 dram-time-reference.csv。曲线已输出 PDF 和 PNG。"]
    (args.output / "STEADY-QUALITY-REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args):
    check_storage(args)
    state(args, "VERIFYING_FROZEN_INPUTS")
    initial, builder, packer = check_inputs(args)
    args.work.mkdir()
    pilot(args)
    data = {}
    snapshot = args.work / "g3-final-pq"
    for method in METHODS:
        state(args, "RUNNING", method=method, rounds=ROUNDS)
        data[method] = run_driver(args, method, initial, build_plan(args, method), CAPACITY,
                                  export=snapshot if method == "G3-final" else None)
        check_replay(data[method], method)
        state(args, "METHOD_COMPLETE", method=method)
    data["Rebuilt"] = rebuild(args, initial, snapshot, builder, packer)
    check_replay(data["Rebuilt"], "Rebuilt")
    report(args, data)
    state(args, "COMPLETE", report=str(args.output / "STEADY-QUALITY-REPORT.md"))


if __name__ == "__main__":
    os.environ["TZ"] = "America/Los_Angeles"
    time.tzset()
    parser = argparse.ArgumentParser()
    for file in ("output", "ram", "driver", "work", "small"):
        parser.add_argument(file, type=Path)
    args = parser.parse_args()
    try:
        run(args)
    except Exception as error:
        latest = sorted(args.output.glob("*.jsonl"), key=lambda p: p.stat().st_mtime)
        last = rows(latest[-1])[-3:] if latest else []
        state(args, "STOPPED", error=str(error),
              last=[dict(phase=r["phase"], round=r.get("batch"), zero=r.get("new_zero_indegree")) for r in last])
        raise
