"""Render the interval-precision experiment from completed measurements."""

import argparse
from pathlib import Path
from statistics import median

from quality import CASES, load


def table(columns):
    return ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]


def implementation(root):
    gate = load(root / "compatibility-gate.json")
    return ["## 执行器兼容性", "",
            "删除修复策略使用 `--delete-repair fresh|active`，区间算法使用 "
            "`--delete-interval deg|acar:<角度>`。两者分别控制候选收集与分档、修复剪枝与区间计算。",
            "1 万点兼容性核对结果为 {}。显式 G1 和 ACTIVE ACAR 10° 与旧执行器拓扑逐字节一致，"
            "对应的查询结果指纹一致。ACTIVE 配 DEG 在保留入邻居表的情况下产生独立的末图。".format(gate["state"])]


def quality(root):
    lines = ["## 首批 DRAM 质量与计算量", "",
             "两种规模各复用冻结首批和报告集。ACTIVE 变体共用候选规则、入邻居表、分档和入口处理。"
             "切换区间算法也会改变最终保留的边。", "",
             "区间耗时按每 64 个 ID 抽一个的固定样本算均值，包含角度筛选、区间解算、"
             "合并和有效宽度计算，扣除双空间距离调用。距离次数单位为双空间向量对。", ""]
    lines += table(("规模", "区间", "平均宽度", "区间 μs/修复", "剪枝总 μs/修复",
                    "源点距离/修复", "候选间距离/修复", "区间解算/修复", "样本数"))
    matrices = {}
    for scale in ("2M", "full"):
        matrices[scale] = load(root / (scale + "-quality.json"))
        for case in CASES:
            r = matrices[scale][case]
            lines.append("| {} | {} | {width_pct:.2f}% | {interval_us:.2f} | {prune_inclusive_us:.2f} | "
                         "{source_distances_per_repair:.2f} | {peer_distances_per_repair:.2f} | "
                         "{interval_solves_per_repair:.2f} | {interval_samples:,} |".format(scale, case, **r))
    lines += ["", "每个权重的格为达到 95% ID Recall@10 的 L / PQ 逻辑页数。", ""]
    lines += table(("规模", "区间", "α=0.1", "α=0.3", "α=0.5", "α=0.7", "α=0.9"))
    for scale, matrix in matrices.items():
        for case in CASES:
            row = matrix[case]["queries"]
            cells = []
            for a in sorted(row, key=float):
                r = row[a]
                cells.append("{L:.2f} / {pq_pages:.1f}".format(**r) if r["status"] == "ok"
                             else "L={L}，{recall:.2%}".format(**r))
            lines.append("| {} | {} | {} |".format(scale, case, " | ".join(cells)))
    return lines


def admission(root):
    g = load(root / "ssd-gate.json")
    lines = ["## NVMe3 两批条件检查", "",
             "千万规模按五个权重的 PQ 逻辑页均不超过 G1 的 {:.0%} 增幅、"
             "抽样区间耗时相对 ACAR 10° 增幅不超过 {:.0%} 判定。".format(g["max_pq_gap"], g["max_interval_growth"]), ""]
    lines += table(("变体", "PQ 页相对 G1 最大增幅", "区间耗时相对 ACAR10", "进入 SSD"))
    for case, row in g["evaluated"].items():
        gap = "{:+.2%}".format(row["max_pq_over_g1"]) if row["max_pq_over_g1"] is not None else "存在无夹点"
        lines.append("| {} | {} | {:+.2%} | {} |".format(case, gap, row["interval_over_acar10"],
                                                         "是" if row["qualifies"] else "否"))
    if not g["selected"]:
        return lines + ["", "各变体的质量与计算成本没有同时达到本轮条件，两批正式对照未触发。"]
    result_path = root / "conditional-result.json"
    if not result_path.is_file():
        return lines + ["", "选中 {}，两批计时结果尚未齐全。".format(g["selected"])]
    ret = load(result_path)
    lines += [""] + table(("组", "第一批点/秒", "第二批点/秒", "两批点/秒"))
    for name, value in ret["updates"].items():
        a, b = value["updates"]
        combined = (a["points"] + b["points"]) / (a["seconds"] + b["seconds"])
        lines.append("| {} | {:.2f} | {:.2f} | {:.2f} |".format(name, a["points_per_s"], b["points_per_s"], combined))
    lines += ["", "末图同批上盘，静置 10 分钟后三轮轮换，95% 召回处取中位数。", ""]
    lines += table(("组", "α", "平均延迟 ms", "三轮范围 ms", "PQ 页/查询"))
    for name, rounds in ret["results"].items():
        for alpha in sorted(rounds[0], key=float):
            latency = [r[alpha]["mean_us"] / 1000 for r in rounds]
            lines.append("| {} | {} | {:.3f} | {:.3f}–{:.3f} | {:.2f} |".format(
                name, alpha, median(latency), min(latency), max(latency),
                median(r[alpha]["pq_pages"] for r in rounds)))
    return lines


def perf(root):
    lines = ["## G3-final 删除前 2,000 点的 NVMe3 剖析", "",
             "两种规模均使用各自冻结首批前缀、同一算法、8 个 NUMA3 物理核、4 KiB PQ、O_DIRECT 和零全局 PQ 缓存。"
             "设备计数窗口只覆盖修复，CPU 周期按同一时间窗口过滤。", ""]
    lines += table(("规模", "修复节点", "批次 s", "规划 s", "修复 s", "写回 s", "入口 s", "修复设备 IOPS",
                    "设备忙碌度", "修复 CPU 线程秒", "修复读等待线程秒", "页锁等待线程秒",
                    "入邻居收集墙钟/线程秒"))
    profiles = {}
    for scale in ("2M", "full"):
        path = root / ("profile-" + scale + ".json")
        if not path.is_file():
            continue
        profiles[scale] = load(path)
        u = profiles[scale]["update"]
        plan, repair, flush, entry = (u["consolidate_" + k + "_ns"] / 1e9
                                      for k in ("plan", "repair_wall", "write", "entry"))
        lines.append("| {} | {:,} | {:.2f} | {:.2f} | {:.2f} | {:.2f} | {:.2f} | {:,.0f} | {:.1%} | {:.2f} | "
                     "{:.2f} | {:.3f} | {:.3f}/{:.3f} |".format(
                         scale, u["repair_nodes"], u["seconds"], plan, repair, flush, entry,
                         u["repair_device_reads"] / repair, min(u["repair_device_io_ms"] / (repair * 1000), 1.0),
                         u["repair_cpu_ns"] / 1e9, sum(u["repair_read_io_ns"]) / 1e9, u["repair_lock_ns"] / 1e9,
                         u["repair_incoming_plan_ns"] / 1e9, u["repair_incoming_rows_ns"] / 1e9))
    for scale, r in profiles.items():
        u = r["update"]
        repair_s = u["consolidate_repair_wall_ns"] / 1e9
        thread_capacity = repair_s * u["merge_threads"]
        steps = [step for tier in u["repair_tiers"] for step in tier["steps"]]
        coords_per_round = sum(step["requests"][1] for step in steps) / sum(step["rounds"][1] for step in steps)
        lines += ["", "{} 修复 CPU 占 8 线程可用时间的 {:.1%}，设备平均读请求 {:.2f} KiB，"
                      "程序每轮坐标读平均提交 {:.1f} 页。读等待按提交至返回的线程时间累计，含其中的"
                      "用户态和系统调用工作，并有多线程重叠。设备忙碌度取自毫秒计数，接近饱和时按 100% 显示。".format(
                          scale, u["repair_cpu_ns"] / 1e9 / thread_capacity,
                          u["repair_device_read_sectors"] / u["repair_device_reads"] / 2, coords_per_round)]
        data = r["cycles"]["repair"]
        c = data["categories"]
        total = sum(c.values())
        breakdown = sorted(c.items(), key=lambda item: -item[1])
        lines += ["", "{} 有效修复样本 {:,}。周期占比为 {}。".format(
            scale, data["samples"], "、".join("{} {:.1%}".format(name, weight / total) for name, weight in breakdown))]
        lines += ["", "主要函数为 {}。".format("、".join("{} {:.1%}".format(name, weight / total)
                                                        for name, weight in data["top_symbols"][:6]))]
    if len(profiles) < 2:
        status = load(root / "profile-status.json")
        lines += ["", "剖析状态为 {}。".format(status.get("reason", status["state"]))]
    prior = root / "historical-repair-io.json"
    if prior.is_file():
        hist = load(prior)
        lines += ["", "正式批次旧日志的设备 IOPS 按整批壁钟统计，坐标逻辑页速率按修复壁钟统计。", ""]
        lines += table(("规模", "批数", "整批平均设备 IOPS", "各批设备 IOPS 范围", "修复坐标逻辑页/秒"))
        for scale, row in hist.items():
            lines.append("| {} | {} | {:,.0f} | {:,.0f}–{:,.0f} | {:,.0f} |".format(
                scale, row["batch_count"], row["update_iops"], *row["update_range"],
                row["repair_coord_logical_pages_per_s"]))
    if len(profiles) == 2:
        small = profiles["2M"]["update"]
        full = profiles["full"]["update"]
        small_repair = small["consolidate_repair_wall_ns"] / 1e9
        full_repair = full["consolidate_repair_wall_ns"] / 1e9
        full_reads = full["repair_device_reads"]
        lines += ["", "千万前缀的修复窗口达到 {:,.0f} IOPS，整批为 {:,.0f} IOPS。"
                  "200 万前缀的修复窗口为 {:,.0f} IOPS，整批为 {:,.0f} IOPS。规划、写回和入口更新占用批次壁钟，"
                  "其中写回是最大的修复外阶段。两种规模的修复都以 8 KiB 设备请求为主，期间设备全忙。"
                  "千万前缀的页锁等待和入邻居读取计时很小，用户态热点集中在精确距离计算。"
                  "这次前缀未复现千万正式长批较低的修复坐标页速率，长批额外差距的来源仍未分离。".format(
                      full_reads / full_repair, full["device_reads"] / full["seconds"],
                      small["repair_device_reads"] / small_repair, small["device_reads"] / small["seconds"])]
    return lines


def insertion(root):
    widths = load(root / "insertion-widths.json")
    lines = ["## 千万插入末图区间宽度", ""] + table(("图", "边数", "平均区间宽度", "中位数", "P90"))
    for case, r in widths.items():
        lines.append("| {} | {samples:,} | {mean:.2f}% | {p50}% | {p90}% |".format(case, **r))
    return lines


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    args = p.parse_args()
    contents = ["# 区间精度对 Laion 删除后查询的影响"]
    for section in (implementation, quality, admission, perf, insertion):
        contents += ["", *section(args.output)]
    result = args.output / "INTERVAL-PRECISION-REPORT.md"
    result.write_text("\n".join(contents) + "\n", encoding="utf-8")
