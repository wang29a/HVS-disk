"""Summarize the update replay measurements and interval refresh policy."""

import argparse
import json
from pathlib import Path


NANO = 1e9
METHODS = {"deg": "FreshDiskANN 式", "active": "ACTIVE"}
MODES = {"always": "总是重剪", "deferred": "区间延迟更新"}


def read(root, name):
    return json.loads((root / (name + ".json")).read_text())


def metrics(rows):
    return (sum(p["lock_ns"] for p in rows) / NANO,
            [sum(p["read_ns"][f] for p in rows) / NANO for f in range(3)],
            sum(sum(p["requests"]) for p in rows))


def report(root):
    if read(root, "status")["state"] != "SSD_COMPLETE" or read(root / "simulation8", "simulation-status")["state"] != "COMPLETE":
        raise ValueError("incomplete replay or simulation")
    small = read(root / "small", "validation")
    deletes, inserts = (read(root, part + "-results") for part in ("delete", "insert"))
    sim = read(root / "simulation8", "results")
    sensitivity = read(root / "sim", "results")
    if sim["threads"] != 8:
        raise ValueError("primary model must match the fifth-round insertion concurrency")
    if len(small) != 5 or any(v["before"]["files"] != v["after"]["files"] for v in small.values()):
        raise ValueError("10K replay equality gate failed")
    lines = [
        "# Laion 删除扩展、插入与区间刷新",
        "",
        "精确删除使用 AVX-512，并发拓扑写回沿用上一轮。200 万图删除前 2,000 个 ID，"
        "100 万初始图插入前 2,000 点。SSD 测量在 NVMe3 O_DIRECT 上，按线程数绑定 NUMA3 物理核，"
        "每格一个有效轮次。1 万点上按相同轨迹分别核对拓扑、坐标、PQ、入口与状态侧表。"
        "插入的字节核对固定单线程，避免并发插入顺序影响图结构。",
        "",
        "## FreshDiskANN 式删除扩展",
        "",
        "原规划逐页扫拓扑。并行版每次预读至多 48 页，把各页涉及已删除邻居的行按原顺序汇总，"
        "随后修复复用这些行的旧邻居 ID。修复候选、剪枝、页版本与入度提交规则相同。",
        "",
        "| 线程 | 配置 | 点/秒 | 批次秒 | 规划秒 | 其中拓扑扫描秒 | 并行修复秒 | 写回秒 | 入口与中心秒 | "
        "设备读 IOPS（千/s） | 设备平均 QD | 修复期间程序提交（千/s） | 修复 CPU 核当量 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for threads in ("8", "16", "24"):
        for name in ("current", "parallel-plan"):
            a = deletes[threads][name]
            r = a["raw"]
            if a["graph_sha256"] != deletes[threads]["current"]["graph_sha256"]:
                raise ValueError("parallel plan changed output")
            s = r["seconds"]
            phases = [r["consolidate_" + x + "_ns"] / NANO for x in ("plan", "repair_wall", "write", "entry")]
            _, _, repair_reads = metrics(r["repair_tiers"][0]["steps"])
            lines.append(f"| {threads} | {name} | {r['points_per_s']:.2f} | {s:.3f} | {phases[0]:.3f} | "
                         f"{r['repair_scan_ns']/NANO:.3f} | {phases[1]:.3f} | {phases[2]:.3f} | "
                         f"{phases[3]:.3f} | {r['device_reads']/s/1000:.1f} | "
                         f"{r['device_weighted_io_ms']/s/1000:.1f} | {repair_reads/phases[1]/1000:.1f} | "
                         f"{r['repair_cpu_ns']/NANO/phases[1]:.2f} |")
    lines.extend(["",
                  "锁时间为页锁获取用时，包含无竞争时的获取成本。读取累计秒包含提交和完成，"
                  "多个线程同一时段的等待会叠加。候选收集和剪枝均发生在并行修复窗口内。",
                  "",
                  "| 线程 | 配置 | 阶段 | 阶段累计线程秒 | 页锁获取（ms） | 拓扑读秒 | 坐标读秒 | PQ 读秒 |",
                  "|---|---|---|---:|---:|---:|---:|---:|"])
    for threads in ("8", "16", "24"):
        for name in ("current", "parallel-plan"):
            r = deletes[threads][name]["raw"]
            serial = r["repair_serial"]
            stages = r["repair_tiers"][0]["steps"]
            parts = (("规划", serial[:1]), ("候选收集", stages[:1]), ("其余修复", stages[1:]),
                     ("写回", serial[1:2]), ("入口与中心", serial[2:]))
            for category, pool in parts:
                lock, times, _ = metrics(pool)
                wall = sum(s["wall_ns"] for s in pool) / NANO
                lines.append(f"| {threads} | {name} | {category} | {wall:.3f} | {lock*1000:.2f} | "
                             + " | ".join(f"{v:.3f}" for v in times) + " |")
    lines.extend(["", "并行规划的线程秒列为主线程的规划经过时间，读取和页锁列汇总扫描工作线程。"
                  "修复期间程序提交率按修复期软件读请求和修复墙钟计算，整批 IOPS 来自块设备计数。"
                  "修复 CPU 核当量按各线程累计 CPU 秒除以修复墙钟计算。"
                  "修复期程序提交率约 31 万次/秒，其读请求几乎全是 8 KiB 坐标页，"
                  "接近上一轮纯 8 KiB fio 的 32.5–32.9 万设备 IOPS。规划和写回降低整批平均读 IOPS。"
                  "随线程增加，修复 CPU 核当量和整批平均队列深度上升，修复墙钟变化很小。",
                  "", "## 插入小批吞吐",
                  "",
                  "SIMD 使用双精度累加做新点和 DEG 反向剪枝。ACTIVE 原生反向剪枝的 float AVX-512 距离仍由原实现计算。"
                  "批末按坐标、PQ、拓扑顺序发布，文件内每轮至多 48 个写请求。"
                  "搜索、剪枝和反向重剪为各更新线程的累计秒，写回是墙钟秒。CPU 为进程用户态与内核态之和。",
                  "",
                  "| 方法 | 模式 | 线程 | 点/秒（前→后） | 变化 | 搜索累计秒 | 新点剪枝累计秒 | 反向重剪累计秒 | "
                  "写回秒 | CPU 秒 | 设备读 IOPS（千/s） |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for m, method in METHODS.items():
        for mode, title in MODES.items():
            for threads in ("8", "16"):
                before, after = (inserts[m][threads][mode][label]["update"] for label in ("before", "after"))
                vx, vy = (r["points_per_s"] for r in (before, after))
                segs = [(r["phase_ns"][1]/NANO, r["phase_ns"][2]/NANO, r["reprune_ns"]/NANO,
                         r["insert_flush_ns"]/NANO, r["update_cpu_us"]/1e6, r["device_reads"]/r["seconds"]/1000)
                        for r in (before, after)]
                lines.append(f"| {method} | {title} | {threads} | {vx:.2f} → {vy:.2f} | {vy/vx-1:+.1%} | " +
                             " | ".join(f"{a:.2f} → {b:.2f}" for a, b in zip(*segs)) + " |")
    lines.extend(["", "## 过时区间刷新模拟", "",
                  "100 万初始图，共 10 批，每批 2 万点。三种策略共用第 5 批插入后、刷新前的快照，"
                  "主结果采用与第五轮相同的 8 个插入线程。按门槛在第 5、10 批刷新，再按第五轮的时间点重排 PQ。"
                  "各分支和第五轮总是重剪末图"
                  "复用同一查询及同一 GT，在 DRAM 下测逻辑 PQ 读页。95% ID Recall@10 处使用相邻 L 内插。",
                  "", "| 策略 | 第 5 批刷新节点 | 第 10 批刷新节点 | 五个 α 的最大 PQ 读页增幅 | 5% 门槛 |",
                  "|---|---:|---:|---:|---|"])
    eligible = []
    for t in ("3", "5", "0"):
        case = sim["cases"][t]
        counts = [sum(r["backlink_refresh_rows"] for r in case[f"refresh{b}"]) for b in (5, 10)]
        worst = max(case["metrics"][a]["pq_pages"]/base["pq_pages"]-1 for a, base in sim["baseline"].items())
        if worst <= .05:
            eligible.append((sum(counts), t))
        label = "不刷新" if t == "0" else f"≥ {t} 条"
        lines.append(f"| {label} | {counts[0]:,} | {counts[1]:,} | {worst:+.2%} | {'通过' if worst <= .05 else '未通过'} |")
    if eligible:
        count, chosen = min(eligible)
        label = "不刷新" if chosen == "0" else f"≥ {chosen} 条"
        lines.extend(["", f"通过的配置里，{label}的累计重剪节点次数最少，为 {count:,} 次。"])
    else:
        lines.extend(["", "三种配置均有至少一个 α 超过 5% 门槛。"])
    lines.extend(["", "| α | 第五轮总是重剪 PQ 页/查询 | ≥3（增幅） | ≥5（增幅） | 不刷新（增幅） |",
                  "|---|---:|---:|---:|---:|"])
    for alpha, r in sim["baseline"].items():
        base = r["pq_pages"]
        changed = [sim["cases"][t]["metrics"][alpha]["pq_pages"] for t in ("3", "5", "0")]
        lines.append(f"| {alpha} | {base:.2f} | " +
                     " | ".join(f"{v:.2f}（{v/base-1:+.2%}）" for v in changed) + " |")
    lines.extend(["", "先用 16 线程做了一次模拟，随后用 8 线程复核，和第五轮基线的插入并发一致。"
                  "并发插入顺序会影响图，本表保留两次的结果范围。", "",
                  "| 策略 | 8 线程最差 α 增幅 | 16 线程最差 α 增幅 |",
                  "|---|---:|---:|"])
    for t in ("3", "5", "0"):
        values = [max(d["cases"][t]["metrics"][a]["pq_pages"]/v["pq_pages"]-1
                      for a, v in d["baseline"].items()) for d in (sim, sensitivity)]
        label = "不刷新" if t == "0" else f"≥ {t} 条"
        lines.append(f"| {label} | {values[0]:+.2%} | {values[1]:+.2%} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    (args.output / "UPDATE-TUNING3-REPORT.md").write_text(report(args.output), encoding="utf-8")
