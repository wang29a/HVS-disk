"""Measure the frozen 100,000-point insertion in DRAM with per-page counters."""
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import run_steady_quality as steady
from prepare_smoke import digest
from run_smoke import write

CPUSET = "16,18,20,22,24,26,28,30"
FILES = ("topology", "coordinates", "pq")
METHODS = ("G1", "G3-final")
CAPACITY = 15_142_155
BASE = 10_142_155
POINTS = 100_000


def check_count(raw, trace):
    for i, file in enumerate(FILES):
        got = sum(stage["reads"][i] for stage in trace["stages"].values())
        if got != raw[file+"_read_pages"]:
            raise RuntimeError(f"{raw['phase']} {file}: traced {got} != native {raw[file+'_read_pages']}")


def preflight(campaign, out, binary):
    evidence = {}
    for method in METHODS:
        fixture = campaign / "gate/one-thread" / method / "final-with-queries"
        origin = fixture / "node2-native"
        old_cmd = json.loads((origin / "replay.log").read_text().splitlines()[0])
        local = out / ("small-"+method)
        local.mkdir()
        cmd = list(old_cmd)
        cmd[1] = "--physcpubind=16"
        cmd[3] = str(binary)
        raw = local / "results.jsonl"
        cmd[12] = str(raw)
        cmd[cmd.index("--dram-export")+1] = str(local/"image")
        env = dict(os.environ, HVS_INSERT_IO_TRACE_DIR=str(local))
        with (local / "run.log").open("w") as log:
            subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        old, new = origin / "image", local / "image"
        if set(p.name for p in old.iterdir()) != set(p.name for p in new.iterdir()) or any(
                digest(new / p.name) != digest(p) for p in old.iterdir()):
            raise RuntimeError(f"instrumentation changed the small final image: {method}")
        old_rows, new_rows = steady.rows(origin / "results.jsonl"), steady.rows(raw)
        key = lambda events:[(r["batch"],r["alpha"],r["L"],r["result_hash"])
                             for r in events if r["phase"]=="query"]
        if key(old_rows) != key(new_rows):
            raise RuntimeError(f"instrumentation changed the small query fingerprint: {method}")
        for op in ("insert", "refresh"):
            data = [r for r in new_rows if r["phase"]==op]
            if data:
                row, = data
                check_count(row, json.loads((local/f"{op}-1.json").read_text()))
        evidence[method] = dict(query_fingerprints=len(key(new_rows)), final_image_equal=True)
    write(out, "preflight", evidence)


def report(out, results):
    lines = ["# 千万插入逻辑读页分解", "",
             "两组均从同一 10,142,155 点图插入 100,000 点。页数为 DRAM 模式的逻辑介质页，"
             "批内缓冲命中由主日志单列。", "",
             "| 方法 | 阶段 | 拓扑读页/点 | 坐标读页/点 | PQ 读页/点 | 占插入读页 |",
             "|---|---|---:|---:|---:|---:|"]
    for method, rows in results.items():
        stats = rows["insert"]
        total = sum(stats["files"][file]["reads"] for file in FILES)
        for op, values in stats["stages"].items():
            if op not in ("refresh","repack"):
                counts = values["reads"]
                lines.append(f"| {method} | {op} | " + " | ".join(f"{n/POINTS:.3f}" for n in counts) +
                             f" | {sum(counts)/total:.2%} |")
    lines += ["", "| 方法 | 文件 | 读请求 | 不同页 | 重复读 | 重复占比 | 最大单页读取次数 |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for method, rows in results.items():
        for file, stat in rows["insert"]["files"].items():
            ratio = stat["repeat"]/stat["reads"] if stat["reads"] else 0
            lines.append(f"| {method} | {file} | {stat['reads']:,} | {stat['unique']:,} | "
                         f"{stat['repeat']:,} | {ratio:.2%} | {max(map(int,stat['histogram']),default=0):,} |")
    lines += ["", "## 写入和周期维护", ""]
    for method, rows in results.items():
        rev = rows["insert"]
        mods = rev["stages"]["backlink"]["edit_requests"][0]
        unique = rev["backlink_unique_topology_pages"]
        writes = " / ".join(f"{rows['insert_raw'][f+'_write_pages']/POINTS:.3f}" for f in FILES)
        lines.append(f"{method} 的反向边修改请求 {mods/POINTS:.3f} 页/点，覆盖 {unique:,} 个不同拓扑页。"
                     f"批量写回为 {writes} 页/点（拓扑 / 坐标 / PQ）。")
    lines += ["", "G3-final 的常规第 1 批无周期维护。以下是同一末图的独立维护探针，"
              "按一次维护覆盖五个 10 万点批次分摊。", "",
              "| 探针 | 拓扑读页/点 | 坐标读页/点 | PQ 读页/点 | 写回页/点（拓扑 / 坐标 / PQ） |",
              "|---|---:|---:|---:|---|"]
    res = results["G3-final"]
    for op in ("refresh","repack"):
        v = res[op]
        reads = [v["files"][file]["reads"]/ (POINTS*5) for file in FILES]
        writes = ([res["refresh_raw"][f+"_write_pages"]/(POINTS*5) for f in FILES] if op=="refresh"
                  else [0,0,v["repack_pq_write_page_equivalent"]/(POINTS*5)])
        lines.append(f"| {op} | " + " | ".join(f"{n:.3f}" for n in reads) +
                     " | " + " / ".join(f"{n:.3f}" for n in writes) + " |")
    lines += ["", "重排读写按 PQ 源页和目标范围的页等价统计。实际第 5 批的刷新工作量另由吞吐实验确定。"]
    (out/"STAGE1-REPORT.md").write_text("\n".join(lines)+"\n")


def main(campaign, out, binary):
    steady.BIND[:] = ["numactl", f"--physcpubind={CPUSET}", "--membind=0"]
    args = SimpleNamespace(output=out, driver=binary)
    steady.state(args, "PROFILE_PREFLIGHT")
    preflight(campaign, out, binary)
    inputs = campaign / "inputs"
    verified = json.loads((inputs/"input-identity.json").read_text())
    for name in ("x-01.bin","y-01.bin"):
        if digest(inputs/name) != verified["truth_and_inserts"][name]:
            raise RuntimeError(f"frozen batch changed: {name}")
    for name, key in (("coordinates.pages", "initial_coordinates"), ("graph.pages","initial_graph")):
        if digest(inputs/"initial"/name) != verified[key]:
            raise RuntimeError(f"frozen graph changed: {name}")
    result = {}
    for method in METHODS:
        trace = out / ("trace-"+method)
        trace.mkdir()
        os.environ["HVS_INSERT_IO_TRACE_DIR"] = str(trace)
        steady.state(args, "PROFILING", method=method)
        ops = [f"1 insert {inputs}/x-01.bin {inputs}/y-01.bin", f"1 audit {BASE+POINTS} -"]
        if method == "G3-final":
            ops.extend(["1 refresh 3 -", "1 repack - -", f"1 audit {BASE+POINTS} -"])
        raw = steady.run_driver(args, method, inputs/"initial", ops, CAPACITY)
        delta, = [r for r in raw if r["phase"]=="zero_delta"]
        if delta["new_zero_indegree"]:
            raise RuntimeError(f"new zero indegree: {method}")
        summary = {}
        for op in ("insert", "refresh", "repack"):
            item = trace/f"{op}-1.json"
            if item.is_file():
                summary[op] = json.loads(item.read_text())
                row, = [r for r in raw if r["phase"]==op]
                summary[op+"_raw"] = row
                if op != "repack":
                    check_count(row,summary[op])
        result[method] = summary
        write(out,"profile-progress",result)
    report(out,result)
    steady.state(args,"PROFILE_COMPLETE",report="STAGE1-REPORT.md")


if __name__ == "__main__":
    c,o,b = map(Path,sys.argv[1:])
    try:
        main(c,o,b)
    except Exception as error:
        steady.state(SimpleNamespace(output=o),"STOPPED",error=str(error))
        raise
