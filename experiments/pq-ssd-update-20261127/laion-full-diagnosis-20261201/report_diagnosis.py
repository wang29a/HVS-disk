"""Render the report from completed diagnostics and device samples."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import median

from delete_summary import GROUPS, TIERS, read


METHODS = ("G1", "G3-final", "G3-lite", "G3-all-expand")


def table(columns):
    return ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]


def digest_logs(args):
    log_data = read(args.output / "delete-logs.json")
    lines = ["## 五批删除 I/O 与 200 万第十一轮对照", "",
             "此表按累计修复次数归一化。同一个节点可在不同批次各计一次。总读页包含规划与写回相关的读取。"]
    lines += [""] + table(("规模", "方法", "批数", "修复次数", "坐标页/修复", "PQ 页/修复",
                            "拓扑页/修复", "修复墙钟 s"))
    for size, groups in log_data.items():
        for name, row in groups.items():
            p = row["pages_per_node"]
            lines.append("| {} | {} | {} | {:,} | {:.2f} | {:.2f} | {:.2f} | {:.2f} |".format(
                size, name, row["batches"], row["nodes"], p["coordinates"], p["pq"], p["topology"], row["repair_wall_s"]))
    lines += ["", "下表为 G3-final 修复工作线程的累计时间和坐标读页，范围为分档计时覆盖的修复步骤。", ""]
    lines += table(("规模", "档", "节点数", "节点占比", "坐标页/修复", "修复线程秒"))
    for size, groups in log_data.items():
        for tier, row in groups["G3-final-delete"]["tiers"].items():
            lines.append("| {} | {} | {nodes:,} | {node_fraction:.2%} | {coord_pages_per_node:.2f} | {thread_s:.2f} |"
                         .format(size, tier, **row))
    lines += ["", "原 SSD 日志记录分档数量与距离计算次数。候选来源和分档节点身份由后面的首批 DRAM 实测提供。"]
    plans = [(size, args.output / name) for size, name in
             (("10.64M", "full-first-candidate-origins.json"), ("2M", "2M-first-candidate-origins.json"))]
    if all(path.is_file() and path.stat().st_size for _, path in plans):
        lines += ["", "从冻结初始图和首批删点只读复算 G3-final 的候选来源。"
                      "入度分位数针对被修复节点，使用修复前图；存活入度排除当批删除来源。", ""]
        lines += table(("规模", "档", "修复数", "原出邻居", "入邻居", "扩展候选",
                        "原入度 p50/p90/p99/最大", "存活入度 p50/p90/p99/最大"))
        for size, path in plans:
            for label, row in zip(TIERS, read(path)["tiers"]):
                total = sum(row["origins"])
                pct = [n / total for n in row["origins"]]
                degrees = ["/".join(map(str, row[field])) for field in ("physical_indegree", "surviving_indegree")]
                lines.append("| {} | {} | {:,} | {:.2%} | {:.2%} | {:.2%} | {} | {} |".format(
                    size, label, row["nodes"], *pct, *degrees))
    return lines


def structures(args):
    data = read(args.output / "delete-structure.json")
    lines = ["## 删除末图结构与固定 L 查询", "",
             "出度和入度只统计存活点。区间宽度为每条存活边的 Merge-2 区间并集宽度，占 α 全域的百分比。"]
    lines += [""] + table(("规模", "图", "存活数", "平均出度", "出度 p50/p90/p99/最大",
                            "入度 p50/p90/p99/最大", "区间宽均值", "宽度 p50/p90/p99/最大"))
    def ranks(row):
        return "/".join(str(row[k]) for k in ("p50", "p90", "p99", "max"))
    for size, groups in data.items():
        for name, counts in groups.items():
            out = counts["out_degree"]
            incoming = counts["in_degree"]
            width = counts["alpha_width_pct"]
            lines.append("| {} | {} | {:,} | {:.2f} | {} | {} | {:.2f}% | {} |".format(
                size, name, counts["live"], out["mean"], ranks(out), ranks(incoming), width["mean"], ranks(width)))
    lines += ["", "完整直方图在 delete-structure.json。下面用相同的 500 条报告查询，固定 L=100。"
                   "每展开节点码数的分母为总展开次数，PQ 码计数包含入口评分。", ""]
    lines += table(("末图", "α", "ID Recall@10", "展开数/查询", "PQ 码/查询", "PQ 码/展开", "PQ 逻辑页/查询"))
    fixed = read(args.output / "fixed-L100.json")
    for name, rows in fixed.items():
        for r in sorted(rows, key=lambda row: row["alpha"]):
            lines.append("| {} | {alpha:.1f} | {recall:.2%} | {expanded_per_query:.2f} | {pq_codes_per_query:.2f} | "
                         "{codes_per_expansion:.2f} | {pq_pages_per_query:.2f} |".format(name, **r))
    lines += ["", "固定 L 的逐查询计数在 fixed-L100-per-query.csv。"]
    g1 = {r["alpha"]: r for r in fixed["G1-delete"]}
    g3 = {r["alpha"]: r for r in fixed["G3-final-delete"]}
    def changes(field):
        return [g3[a][field] / g1[a][field] - 1 for a in sorted(g1)]
    expanded, codes = changes("expanded_per_query"), changes("codes_per_expansion")
    lines += ["", "G3-final 相对 G1 的五权重展开数变化为 {:+.2%} 至 {:+.2%}，"
                  "每次展开评分的 PQ 码数变化为 {:+.2%} 至 {:+.2%}。".format(
                      min(expanded), max(expanded), min(codes), max(codes))]
    shared_path = args.output / "delete-common-edges.json"
    if shared_path.is_file() and shared_path.stat().st_size:
        comparison = read(shared_path)
        totals = []
        lines += ["", "按（源点 ID，目标 ID）对齐两张图的边。", ""]
        lines += table(("图", "边集合", "边数", "区间宽均值", "五个 α 的生效边数"))
        for label in ("g1", "g3"):
            common, only = (comparison[label + "_" + k] for k in ("shared", "only"))
            totals.append(sum(s["width_sum"] for s in (common, only)))
            for scope, s in (("共同", common), ("独有", only)):
                lines.append("| {} | {} | {:,} | {:.2f}% | {} |".format(
                    label.upper(), scope, s["edges"], s["width_sum"] / s["edges"],
                    " / ".join("{:,}".format(v) for v in s["active_edges"])))
        ca, cb = comparison["g1_shared"], comparison["g3_shared"]
        share = (cb["width_sum"] - ca["width_sum"]) / (totals[1] - totals[0])
        lines += ["", "共同边解释了两图净增区间总宽度的 {:.1%}。α=0.1 时，仅共同边就多生效 {:,} 条。"
                      .format(share, cb["active_edges"][0] - ca["active_edges"][0])]
    return lines


def quality(args):
    lines = ["## 首批 1% 删除的 DRAM 质量验证", "",
             "四组复用千万全量 B 图和冻结的首批删除 ID。95% 点由各组同一报告集的相邻实测 L 内插。"]
    lines += [""] + table(("方法", "α", "L@95%", "PQ 逻辑页/查询@95%", "展开/查询@95%", "L 夹点"))
    data = {}
    for name in METHODS:
        data[name] = read(args.output / (name + "-result.json"))
        for r in data[name]["query95"]:
            if r["status"] == "not bracketed":
                lines.append("| {} | {:.1f} | 未达到（L={}，召回 {:.2%}） | — | — | — |".format(
                    name, r["alpha"], r["last_L"], r["last_recall"]))
            else:
                lines.append("| {} | {alpha:.1f} | {L:.2f} | {pq_pages_per_query:.2f} | {expanded_per_query:.2f} | "
                             "{L_lo}–{L_hi} |".format(name, **r))
    lines += [""] + table(("方法", "新增零入度", "不可达存活点", "边数", "轻度修复后出度 26–30"))
    for name, row in data.items():
        u, a, z = row["update"], row["audit"], row["zero"]
        degree = u["repair_tiers"][0]["output_degree"]
        quart = ("{:.2%}（{:,}/{:,}）".format(sum(degree[26:31]) / sum(degree), sum(degree[26:31]), sum(degree))
                 if name != "G1" else "无分档")
        lines.append("| {} | {:,} | {:,} | {:,} | {} |".format(name, z["new_zero_indegree"], a["unreachable_live"],
                                                               a["edges"], quart))
    lines += ["", "候选统计使用首批 DRAM 修复。去重后按原有存活出邻居、存活入邻居、扩展候选的优先顺序归因。", ""]
    lines += table(("方法", "档", "候选总数", "原出邻居", "入邻居", "扩展候选"))
    for name, row in data.items():
        for label, tier in zip(TIERS, row["update"]["repair_tiers"]):
            mix = tier["origins"]
            n = sum(mix)
            if n:
                lines.append("| {} | {} | {:,} | {:.2%} | {:.2%} | {:.2%} |".format(
                    name, "全部" if name == "G1" else label, n, *(value / n for value in mix)))
    lines += ["", "相对 G3-final 的五权重 PQ 逻辑读页变化（α 由 0.1 到 0.9）："]
    base = data["G3-final"]["query95"]
    for method in ("G3-lite", "G3-all-expand", "G1"):
        diffs = [("{:+.2%}".format(r["pq_pages_per_query"] / b["pq_pages_per_query"] - 1)
                  if "pq_pages_per_query" in r and "pq_pages_per_query" in b else "无夹点")
                 for r, b in zip(data[method]["query95"], base)]
        lines.append("")
        lines.append("{} 为 {}。".format(method, "、".join(diffs)))
    return lines


def ssd(args):
    final = read(args.output / "retest-final.json")
    initial = read(args.output / "retest-first-three.json")
    timings = read(args.output / "retest-progress.json")
    flags = [(name, a, r["range_fraction"]) for name, cells in initial.items() for a, r in cells.items()
             if r["range_fraction"] > .10]
    count = len(next(iter(timings.values())))
    layout = read(args.output / "ssd-stage-budget.json")
    lines = ["## 插入末图 SSD 配对重测", "",
             "比较文件同批上盘，静置 600 秒，五个 α 倒序。共完成 {} 轮。"
             "三轮时超过 10% 极差门槛的格有 {} 个。".format(count, len(flags))]
    if layout["coordinate_mode"].startswith("shared"):
        lines += ["", "三图共用重新写入的坐标前缀，各图尾页保持归档的页内布局，尾段的物理偏移改变。"
                      "每张图按原逻辑顺序还原的坐标 SHA-256 一致。"]
    lines += [""] + table(("方法", "α", "均值中位数 ms", "均值范围 ms", "P99 ms", "QPS", "PQ 页/查询"))
    for method, cells in final.items():
        for a, r in sorted(cells.items()):
            lines.append("| {} | {} | {:.3f} | {:.3f}–{:.3f} | {:.3f} | {:.1f} | {:.2f} |".format(
                method, a, r["mean_us"] / 1000, r["min_us"] / 1000, r["max_us"] / 1000,
                r["p99_us"] / 1000, r["qps"], r["pq_read_pages"]))
    lines += ["", "以下先算每轮内的延迟变化，再取中位数和范围。", ""]
    lines += table(("比较", "α", "延迟变化中位数", "各轮范围"))
    comparisons = [("G3-final-insert", "G1-insert")]
    if "full-B" in timings:
        comparisons += [(name, "full-B") for name in ("G1-insert", "G3-final-insert")]
    for method, baseline in comparisons:
        for a in sorted(final[method]):
            paired = [m[a]["mean_us"] / b[a]["mean_us"] - 1
                      for m, b in zip(timings[method], timings[baseline])]
            lines.append("| {} / {} | {} | {:+.2%} | {:+.2%}–{:+.2%} |".format(
                method, baseline, a, median(paired), min(paired), max(paired)))
    previous_path = args.output / "previous-insert-pair.json"
    if previous_path.is_file():
        previous = read(previous_path)
        lines += ["", "与原插入配对三轮相比。", ""]
        lines += table(("方法", "α", "原平均延迟范围 ms", "此次平均延迟范围 ms",
                        "原/此次极差占中位数"))
        for name, rounds in previous.items():
            for a in sorted(final[name]):
                initial_us = [r[a]["mean_us"] for r in rounds]
                r = final[name][a]
                original_range = (max(initial_us) - min(initial_us)) / median(initial_us)
                lines.append("| {} | {} | {:.2f}–{:.2f} | {:.2f}–{:.2f} | {:.1%} / {:.1%} |".format(
                    name, a, min(initial_us) / 1000, max(initial_us) / 1000,
                    r["min_us"] / 1000, r["max_us"] / 1000, original_range, r["range_fraction"]))
    previous_device_path = args.output / "previous-insert-device-windows.json"
    if previous_device_path.is_file():
        old_device = read(previous_device_path)
        observations = old_device["G1-insert"]["0.7"]
        fastest, slowest = (func(observations, key=lambda r: r["mean_ms"]) for func in (min, max))
        max_write = max(p["device_write_mib_s"] for g in old_device.values() for r in g.values() for p in r)
        lines += ["", "原 G1 在 α=0.7 最快与最慢轮为 {:.2f}/{:.2f} ms，对应设备读 IOPS 为 {:,.0f}/{:,.0f}。"
                      "原配对各夹点窗口的设备写带宽峰值为 {:.2f} MiB/s，原始日志未分进程。".format(
                          fastest["mean_ms"], slowest["mean_ms"], fastest["device_read_iops"],
                          slowest["device_read_iops"], max_write)]
    monitor = []
    with (args.output / "nvme3-monitor.jsonl").open() as stream:
        for line in stream:
            try:
                monitor.append(json.loads(line))
            except ValueError:
                continue  # The telemetry subprocess can stop at its last buffered line.
    windows = sorted((win["begin"], win["end"]) for group in timings.values() for run in group
                     for r in run.values() for win in r["bounds"])
    active = []
    index = 0
    for row in monitor:
        now = row["monotonic_s"]
        while index < len(windows) and windows[index][1] < now:
            index += 1
        if index < len(windows) and windows[index][0] <= now and "device_utilization" in row:
            active.append(row)
    temps = [v for r in active for v in r["temperature_c"].values()]
    foreign_cpu = Counter()
    others = Counter()
    unknown = Counter()
    for r in active:
        for uid, rec in r["external_users"].items():
            foreign_cpu[uid] += rec["cpu_jiffies"]
            unknown[uid] = max(unknown[uid], rec["io_unreadable"])
        for p in r["external_io"]:
            if p["open_on_nvme"]:
                others[(p["uid"], p["name"])] += p["read_bytes"] + p["write_bytes"]
    if not active:
        raise ValueError("no telemetry sample overlaps an accepted timing window")
    util = [r["device_utilization"] for r in active]
    iops = [r["read_iops"] for r in active]
    lines += ["", "接受的夹点计时窗口共匹配 {} 条监测样本。设备利用率中位数 {:.1%}，"
                  "设备读 IOPS 中位数 {:,.0f}。秒级利用率原始差分为 {:.1%}–{:.1%}，"
                  "采样时间戳与读取设备计数的时刻略有偏差，单点可超过 100%。".format(
                      len(active), median(util), median(iops), min(util), max(util))]
    lines += ["", ("可读温度 {:.1f}–{:.1f} °C。".format(min(temps), max(temps)) if temps else
                   "node3 未公开可读的 NVMe3 温度传感器，设备节点需要管理员权限读取 SMART。")]
    lines += ["", "其他进程 CPU 按 UID 采样，活跃最高六个为 {}（累计 jiffies）。"
                  "持有 NVMe3 文件描述符且可读取进程计数的外部活动为 {}（进程所有设备合计字节）。"
                  "每个 UID 同时无法读 I/O 计数的进程数峰值见原始采样。".format(
                      foreign_cpu.most_common(6), others.most_common(10))]
    unstable = [(name, a) for name, cells in final.items() for a, r in cells.items()
                if r["range_fraction"] > .10]
    if unstable:
        lines += ["", "最终仍波动超过 10% 的格，比较最快与最慢轮的设备状态。", ""]
        lines += table(("组", "α", "最快/最慢 ms", "设备利用率最快/最慢", "读 IOPS 最快/最慢"))
        for name, a in unstable:
            ordered = sorted([row[a] for row in timings[name]], key=lambda r: r["mean_us"])
            slowfast = []
            for point in (ordered[0], ordered[-1]):
                samples = [r for r in active if any(w["begin"] <= r["monotonic_s"] <= w["end"]
                                                    for w in point["bounds"])]
                slowfast.append(("{:.1%}".format(median(r["device_utilization"] for r in samples)),
                                 "{:,.0f}".format(median(r["read_iops"] for r in samples))) if samples
                                else ("无样本", "无样本"))
            lines.append("| {} | {} | {:.2f}/{:.2f} | {}/{} | {}/{} |".format(
                name, a, ordered[0]["mean_us"] / 1000, ordered[-1]["mean_us"] / 1000,
                slowfast[0][0], slowfast[1][0], slowfast[0][1], slowfast[1][1]))
    return lines


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--partial", action="store_true")
    args = p.parse_args()
    sections = [digest_logs(args), structures(args)]
    have_quality = all((args.output / (name + "-result.json")).exists() for name in METHODS)
    if have_quality or not args.partial:
        sections.append(quality(args))
    if not args.partial:
        sections.append(ssd(args))
    lines = ["# 千万 Laion 删除诊断与插入查询重测"]
    for section in sections:
        lines += ["", *section]
    name = "FULL-LAION-DIAGNOSIS-PRELIMINARY.md" if args.partial else "FULL-LAION-DIAGNOSIS-REPORT.md"
    (args.output / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
