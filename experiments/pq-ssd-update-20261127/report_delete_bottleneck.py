"""Generate the small deletion profile from archived node3 measurements."""

import argparse
import json
from pathlib import Path


THREADS = ("8", "16", "24")
METHODS = {"deg": "FreshDiskANN 式", "active": "ACTIVE"}
TIERS = ("轻", "中", "重")
REPAIR_STEPS = ("候选收集", "Pareto 分层与邻居扩展", "扩展候选 PQ 预筛", "精确读向量、剪枝与区间")
SERIAL_STEPS = ("合并规划", "拓扑写回", "入口与双空间中心更新")
NS = 1e9


def stage_sum(stages, field, index=None):
    if index is None:
        return sum(stage[field] for stage in stages)
    return sum(stage[field][index] for stage in stages)


def time_table(lines, label, threads, stages):
    for name, group in stages:
        cpu = stage_sum(group, "cpu_ns") / NS
        coord, pq, topo = (stage_sum(group, "read_ns", i) / NS for i in (1, 2, 0))
        lines.append(f"| {label} | {threads} | {name} | {cpu:.3f} | {coord:.3f} | {pq:.3f} | {topo:.3f} |")


def read_table(lines, method, threads, data):
    for i, (tier, count) in enumerate(zip(data["repair_tiers"], data["repair_tier_nodes"])):
        if not count:
            continue
        label = "全部" if method == "deg" else TIERS[i]
        rounds = [stage_sum(tier["steps"], "rounds", f) for f in (1, 2, 0)]
        requests = [stage_sum(tier["steps"], "requests", f) for f in (1, 2, 0)]
        by_file_rounds = " / ".join(f"{value / count:.2f}" for value in rounds)
        by_file_requests = " / ".join(f"{req / n:.2f}" if n else "—" for req, n in zip(requests, rounds))
        rate = sum(requests) / data["seconds"] / 1000
        lines.append(f"| {METHODS[method]} | {threads} | {label} | {count:,} | "
                     f"{sum(rounds)/count:.2f} | {by_file_rounds} | {sum(requests)/sum(rounds):.2f} | "
                     f"{by_file_requests} | {rate:.2f} |")


def validate(data):
    for method in METHODS:
        baseline = data[method]["8"]
        for trial in data[method].values():
            if trial["audit"] != baseline["audit"] or trial["graph_sha256"] != baseline["graph_sha256"]:
                raise ValueError(f"{method} graph or audit differs")
        for threads in THREADS:
            update = data[method][threads]["update"]
            if update["repair_tier_nodes"] != baseline["update"]["repair_tier_nodes"]:
                raise ValueError(f"{method} repair counts differ")
            for a, b in zip(update["repair_tiers"], baseline["update"]["repair_tiers"]):
                for field in ("distance_pairs", "range_counts"):
                    if a[field] != b[field]:
                        raise ValueError(f"{method} {field} differ")
                for field in ("rounds", "requests"):
                    if [step[field] for step in a["steps"]] != [step[field] for step in b["steps"]]:
                        raise ValueError(f"{method} I/O {field} differ")


def report(root):
    data = json.loads((root / "results.json").read_text())
    inputs = json.loads((root / "inputs.json").read_text())
    validate(data)
    retry_note = ""
    rejected = root / "deg-t16-smt.json"
    if data["deg"]["16"]["label"] != "deg-t16" and rejected.is_file():
        peak = max(window["busy"] for window in json.loads(rejected.read_text()))
        retry_note = f"FreshDiskANN 式 16 线程的首次测点因 SMT 峰值 {peak:.1%} 作废并重跑。"
    overview = []
    for method, label in METHODS.items():
        rows = [data[method][t]["update"] for t in THREADS]
        rates = [row["points_per_s"] for row in rows]
        depths = [row["device_weighted_io_ms"] / (row["seconds"] * 1000) for row in rows]
        overview.append(
            f"{label} 从 8 到 16 线程的吞吐变化为 {rates[1]/rates[0]-1:+.1%}，"
            f"从 16 到 24 线程为 {rates[2]/rates[1]-1:+.1%}。"
            f"三档平均设备队列深度为 {depths[0]:.1f}、{depths[1]:.1f}、{depths[2]:.1f}。"
        )
    active = data["active"]["8"]["update"]
    waits = [sum(sum(step["read_ns"]) for step in tier["steps"]) for tier in active["repair_tiers"]]
    share = sum(active["repair_tier_nodes"][1:]) / sum(active["repair_tier_nodes"])
    overview.append(
        f"8 线程下，ACTIVE 中重度合计占 {share:.1%} 的修复节点，"
        f"贡献 {sum(waits[1:])/sum(waits):.1%} 的修复读路径线程时间。"
    )
    lines = [
        "# Laion 200 万 · 删除瓶颈剖析",
        "",
        "同一张 200 万点初始图、同一删除轨迹前 2,000 点。FreshDiskANN 式使用 DEG 邻居绕接，"
        "ACTIVE 使用只筛新增候选的 K=40，两者均用精确距离完成最终剪枝。4 KiB BFS PQ、"
        "零全局缓存、增量中心维护、NVMe3 O_DIRECT。逐次恢复工作文件，上盘后同步并静置 30 秒。"
        "8、16、24 线程分别绑定 NUMA3 物理核 72–79、72–87、72–95，内存绑定 NUMA3。"
        "计时前检查目标核与同核 SMT，组平均负载不得超过 10%。"
        "每格保留一个有效轮次。" + retry_note + "用户态 CPU 周期使用独立的两次 8 线程回放。",
        "",
        "删除 ID SHA256 " + inputs["trajectory_sha256"] + "。",
        "",
        " ".join(overview),
        "",
        "## 线程扩展与设备",
        "",
        "| 方法 | 线程 | 批耗时（s） | 删除点/s | 设备读/总 IOPS（千/s） | 平均设备队列深度 | "
        "修复期 CPU 核当量 | 修复线程 CPU 占可用时长 | 同核 SMT 峰值 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method, label in METHODS.items():
        for threads in THREADS:
            result = data[method][threads]
            r = result["update"]
            seconds = r["seconds"]
            read_rate = r["device_reads"] / seconds / 1000
            total = (r["device_reads"] + r["device_writes"]) / seconds / 1000
            depth = r["device_weighted_io_ms"] / (seconds * 1000)
            cores = r["repair_cpu_ns"] / r["consolidate_repair_wall_ns"]
            lines.append(f"| {label} | {threads} | {seconds:.2f} | {r['points_per_s']:.2f} | "
                         f"{read_rate:.2f} / {total:.2f} | {depth:.2f} | {cores:.2f} | "
                         f"{cores/int(threads):.1%} | {result['core_sibling_peak']:.1%} |")
    lines.extend([
        "", "设备 IOPS 取 NVMe3 块设备计数差。队列深度取加权在途毫秒数除以批次毫秒数。"
        "CPU 核当量取修复线程累计 CPU 秒除以并行修复的墙钟秒。删除标记、规划、修复、写回和入口更新在批次计时内。"
        "预加载、工作图复制、静置、末图结构审计和哈希在计时区间外。",
        "",
        "| 方法 | 线程 | 规划墙钟（s） | 并行修复墙钟（s） | 写回墙钟（s） | 入口与中心墙钟（s） |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for method, label in METHODS.items():
        for threads in THREADS:
            r = data[method][threads]["update"]
            phases = [r["consolidate_" + phase + "_ns"] / NS
                      for phase in ("plan", "repair_wall", "write", "entry")]
            lines.append(f"| {label} | {threads} | " + " | ".join(f"{value:.3f}" for value in phases) + " |")
    lines.extend([
        "", "## 阶段 CPU 时间与文件读取耗时",
        "",
        "以下单位为累计线程秒。CPU 时间包含用户态与系统态。文件读取从调用存储读接口到完成，"
        "包括提交成本，两列时间有重叠。不同线程的读取也会重叠。",
        "",
        "| 方法 | 线程 | 阶段 | CPU 秒 | 坐标读取秒 | PQ 读取秒 | 拓扑读取秒 |",
        "|---|---:|---|---:|---:|---:|---:|",
    ])
    for method, label in METHODS.items():
        for threads in THREADS:
            r = data[method][threads]["update"]
            groups = [(name, [r["repair_serial"][step]]) for step, name in enumerate(SERIAL_STEPS)]
            groups.extend((name, [tier["steps"][step] for tier in r["repair_tiers"]])
                          for step, name in enumerate(REPAIR_STEPS))
            time_table(lines, label, threads, groups)

    lines.extend([
        "", "### ACTIVE 各修复档的分阶段 CPU 与读等待", "",
        "| 档位 | 线程 | 阶段 | CPU 秒 | 坐标读取秒 | PQ 读取秒 | 拓扑读取秒 |",
        "|---|---:|---|---:|---:|---:|---:|",
    ])
    for threads in THREADS:
        r = data["active"][threads]["update"]
        for label, tier in zip(TIERS, r["repair_tiers"]):
            time_table(lines, label, threads, ((name, [step]) for name, step in zip(REPAIR_STEPS, tier["steps"])))
    lines.extend([
        "", "## 修复读轮数和并发", "",
        "一次读轮对应工作线程发起一组非空直接读取并等到该组完成。"
        "最终候选已知后的大批预取也会因每组最多 48 页而产生多轮。"
        "三文件顺序均为坐标／PQ／拓扑。最后一列是各档程序提交请求数除以整批墙钟时间。"
        "ACTIVE 各档共用同一设备队列，批级设备 IOPS 和队列深度见前表。",
        "",
        "| 方法 | 线程 | 档位 | 修复节点 | 轮/节点 | 三文件轮/节点 | 请求/轮 | 三文件请求/轮 | "
        "该档提交（千请求/s） |",
        "|---|---:|---|---:|---:|---|---:|---|---:|",
    ])
    for method in METHODS:
        for threads in THREADS:
            read_table(lines, method, threads, data[method][threads]["update"])
    lines.extend([
        "", "8 线程下，每个阶段的平均读轮数如下。收集和扩展决定下一阶段的候选范围。预筛结束后，"
        "进入最终剪枝的候选列表已知，最后一列也计入按 48 页切开的实际读轮。",
        "", "| 方法 | 档位 | 候选收集 | 分层与扩展 | PQ 预筛 | 最终候选坐标页 |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for method in METHODS:
        r = data[method]["8"]["update"]
        for i, (count, tier) in enumerate(zip(r["repair_tier_nodes"], r["repair_tiers"])):
            if count:
                label = "全部" if method == "deg" else TIERS[i]
                rounds = [sum(stage["rounds"]) / count for stage in tier["steps"]]
                lines.append(f"| {METHODS[method]} | {label} | "
                             + " | ".join(f"{value:.2f}" for value in rounds) + " |")

    lines.extend([
        "", "## 每次修复的计算量", "",
        "双空间的一对距离计一次。源点到候选包含 ACTIVE 的旧邻居重分层、扩展候选 PQ 预筛和最终候选打分。"
        "区间候选指进入可用区间计算的候选，区间求解指实际执行的标量不等式求解。",
        "",
        "| 方法 | 档位 | 修复节点 | 源点到候选/节点 | 其中 PQ 预筛/节点 | 候选间/节点 | "
        "区间候选/节点 | 区间不等式求解/节点 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for method in METHODS:
        r = data[method]["8"]["update"]
        for i, (count, tier) in enumerate(zip(r["repair_tier_nodes"], r["repair_tiers"])):
            if not count:
                continue
            label = "全部" if method == "deg" else TIERS[i]
            source, pairs, screened = (value / count for value in tier["distance_pairs"])
            ranges, solves = (value / count for value in tier["range_counts"])
            lines.append(f"| {METHODS[method]} | {label} | {count:,} | {source+screened:.2f} | "
                         f"{screened:.2f} | {pairs:.2f} | {ranges:.2f} | {solves:.2f} |")
    lines.extend([
        "", "## 用户态 CPU 周期", "",
        "perf cycles:u 以 97 Hz 采样，按样本 period 加权，只取开始标记删除到合并完成的区间。"
        "采样版保留距离和区间函数的符号边界以便归因。周期占比的分母为用户态采样，不含内核周期和线程阻塞。",
        "", "| 类别 | FreshDiskANN 式 | ACTIVE |", "|---|---:|---:|",
    ])
    weights = [data[m]["cycles"]["cycles"]["weighted_cycles"] for m in METHODS]
    for category in sorted(set().union(*weights), key=lambda c: -sum(w.get(c, 0) / sum(w.values()) for w in weights)):
        a, b = (w.get(category, 0) / sum(w.values()) for w in weights)
        lines.append(f"| {category} | {a:.1%} | {b:.1%} |")
    first, second = (data[m]["cycles"]["cycles"]["samples"] for m in METHODS)
    lines.extend(["", f"有效样本数分别为 {first:,}、{second:,}。", "", "## 结构复核", ""])
    for method, label in METHODS.items():
        audit = data[method]["8"]["audit"]
        lines.append(f"{label} 各线程档与独立采样轮的末图逐字节一致。"
                     f"新增零入度 {audit['new_zero_indegree']}，不可达存活节点 {audit['unreachable_live']:,}。")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    (args.root / "DELETE-BOTTLENECK-REPORT.md").write_text(report(args.root), encoding="utf-8")
