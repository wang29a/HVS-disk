"""Render the small deletion tuning experiments from archived measurements."""

import argparse
import json
from pathlib import Path


NANO = 1e9
FILES = ("topology", "coordinates", "pq")
METHODS = {"deg": "FreshDiskANN 式", "active": "ACTIVE"}
NAMES = {"current": "现状", "serial": "并发写回＋入口复用", "batched-reads": "再合并扩展读", "adc": "再换 ADC 分层"}


def read(root, name):
    return json.loads((root / (name + ".json")).read_text())


def by_tier(row, tier, what, phase=None):
    points = row["repair_tier_nodes"][tier]
    stages = row["repair_tiers"][tier]["steps"]
    if phase is not None:
        stages = [stages[phase]]
    return [sum(s[what][i] for s in stages) / points for i in range(len(FILES))]


def report(root):
    if read(root, "status")["state"] != "SSD_COMPLETE" or read(root, "validate-status")["state"] != "COMPLETE":
        raise ValueError("missing finished run")
    small = read(root / "small", "validation")
    quality = read(root / "quality", "quality")
    est = read(root / "estimate", "requests")
    runs, fio = (read(root, name) for name in ("replays", "fio-mixed"))
    if len(fio) != 8:
        raise ValueError("incomplete mixed-read matrix")
    matching = [r for r in fio if max(abs(r["fractions"][f] - r["target"][f]) for f in FILES) < .01]
    if not matching:
        raise ValueError("no fio result matches the target request mix within one percentage point")
    peak = max(r["total_iops"] for r in matching)
    lines = [
        "# Laion 删除优化探究 2", "",
        "Laion 200 万初始图和相同轨迹前 2,000 个删除 ID，NVMe3 O_DIRECT。"
        "4 KiB BFS PQ，增量中心，ACTIVE 有限预筛 K=40。合并的精确距离默认 SIMD。"
        "每种方法各用 8 和 16 个 NUMA3 物理核，每格一轮，工作图恢复后静置 30 秒。"
        "10 万质量门槛和 200 万读请求估算在 DRAM 上执行。",
        "",
        "## 并发写回与入口复用",
        "",
        "写回按原来的物理页顺序处理。对连续、入度更新目标互不相交的页，"
        "锁住全部相关页并核对页版本和入度预留后，一次提交多个 8 KiB 写请求。"
        "全部写完成后按原页序提交入度、反向表和版本，再进入下一组。冲突或预留失败回到原逐页路径。"
        "批次内同一页的修复行与清空行仍在同一写入里。部分写失败会将执行器置为失败状态。",
        "",
        "ACTIVE 在更新中心后，需要把旧入口和所有修复源重新按新中心评分。"
        "删除前先按原累加顺序读取要扣减的向量，计算暂存的新中心。"
        "修复线程在源点坐标仍驻留于本次操作缓冲区时计算其入口分数，"
        "合并按原顺序使用评分。中心和入口继续在拓扑写回后发布。",
        "",
        "| 方法 | 线程 | 写回墙钟秒（现状→优化） | 写轮数（现状→优化） | 优化每轮平均页 / 最大 |",
        "|---|---:|---:|---:|---:|",
    ]
    for m, title in METHODS.items():
        if small[m]["baseline"]["files"] != small[m]["optimized"]["files"]:
            raise ValueError("10K graph/state equivalence failed")
        for t in ("8", "16"):
            case = runs[m][t]
            a, b = (case[n]["raw"] for n in ("current", "serial"))
            for name in set(case) - {"adc"}:
                if case[name]["graph_sha256"] != case["current"]["graph_sha256"]:
                    raise ValueError("byte equality failed for non-ADC changes")
            x, y = (v["consolidate_write_ns"] / NANO for v in (a, b))
            lines.append(f"| {title} | {t} | {x:.3f} → {y:.3f} | "
                         f"{a['repair_write_rounds']:,} → {b['repair_write_rounds']:,} | "
                         f"{b['topology_write_pages']/b['repair_write_rounds']:.1f} / {b['repair_write_max']} |")
    lines.extend([
        "", "1 万点两批删除后，两种方法的拓扑、入口元数据、增量中心总和和删除状态均逐字节一致。"
        "校验覆盖并发拓扑写、入口评分复用、邻居坐标与拓扑预读。", "",
        "| ACTIVE | 入口评分阶段坐标向量数 | 评分坐标页 | 评分墙钟秒 | 扣减中心坐标页 | "
        "扣减中心墙钟秒 | 前沿筛选墙钟秒 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for t in ("8", "16"):
        for name in ("current", "serial"):
            u = runs["active"][t][name]["raw"]
            lines.append(f"| {t} 线程 {NAMES[name]} | {u['entry_score_vectors']:,} | {u['entry_score_pages']:,} | "
                         f"{u['entry_score_ns']/NANO:.3f} | {u['center_delta_pages']:,} | "
                         f"{u['center_delta_ns']/NANO:.3f} | {u['entry_frontier_ns']/NANO:.3f} |")
    lines.extend(["", "优化配置中，修复线程内完成的评分计入并行修复时间。扣减中心移动到修复开始前，"
                  "表中仍单列其耗时。", "", "## 吞吐与设备读 IOPS", "",
                  "| 方法 | 线程 | 配置 | 点/秒 | 对现状变化 | 修复墙钟秒 | 修复 CPU 秒 | 设备读 IOPS（千/s） |",
                  "|---|---:|---|---:|---:|---:|---:|---:|"])
    for m, title in METHODS.items():
        for t in ("8", "16"):
            rs = runs[m][t]
            control = rs["current"]["raw"]["points_per_s"]
            if m == "active" and (("adc" in rs) != quality["passes"]):
                raise ValueError("ADC SSD runs do not match the 100K gate")
            for name, trial in rs.items():
                u = trial["raw"]
                rate = u["points_per_s"]
                lines.append(f"| {title} | {t} | {NAMES[name]} | {rate:.2f} | {rate/control-1:+.1%} | "
                             f"{u['consolidate_repair_wall_ns']/NANO:.3f} | {u['repair_cpu_ns']/NANO:.2f} | "
                             f"{u['device_reads']/u['seconds']/1000:.1f} |")
    lines.extend([
        "", "## fio 文件混合与提交方式",
        "",
        "fio 用同一阶段读取三个实际索引文件，每个文件的请求大小固定。"
        "速率配比分别取上轮 8 线程 ACTIVE 的拓扑、坐标、PQ 页请求比例，"
        "任务数为 8 或 16，名义总深度 64，预热 3 秒、测量 12 秒。"
        "上轮纯 8 KiB 随机读在总深度 64 下为 325.6–328.8 千 IOPS，"
        "本轮混合读包含 4 KiB PQ，并保留三个文件各自的大小。"
        "fio 负载只有读取，执行器还有有依赖的阶段和写回。",
        f"目标比例误差小于 1 个百分点的 fio 测点最高达到 {peak/1000:.1f} 千 IOPS。",
        "",
        "| 任务数 | 目标 IOPS（千/s） | 实测 IOPS（千/s） | 目标拓扑 / 坐标 / PQ | 实测拓扑 / 坐标 / PQ | 平均设备 QD |",
        "|---|---:|---:|---|---|---:|",
    ])
    for r in fio:
        target = " / ".join(f"{r['target'][f]:.1%}" for f in FILES)
        mix = " / ".join(f"{r['fractions'][f]:.1%}" for f in FILES)
        lines.append(f"| {r['jobs']} | {r['offered']/1000:.0f} | {r['total_iops']/1000:.1f} | "
                     f"{target} | {mix} | {r['device_qd']:.1f} |")
    lines.extend([
        "", "ACTIVE 的批量读取变体，在分层前合并源点及旧邻居的坐标页，确定分层后合并待扩展拓扑页。"
        "以下只统计分层与扩展阶段实际提交。平均每轮请求数取总请求除以总轮数。",
        "",
        "| 线程 | 档位 | 串行提交→批量读（轮/节点） | 平均每轮请求（前→后） |",
        "|---|---|---:|---:|",
    ])
    for t in ("8", "16"):
        a, b = (runs["active"][t][n]["raw"] for n in ("serial", "batched-reads"))
        for tier, name in ((1, "中"), (2, "重")):
            before, after = (sum(by_tier(r, tier, "rounds", phase=1)) for r in (a, b))
            nr0, nr1 = (sum(by_tier(r, tier, "requests", phase=1)) for r in (a, b))
            lines.append(f"| {t} | {name} | {before:.2f} → {after:.2f} | {nr0/before:.2f} → {nr1/after:.2f} |")

    label = "通过" if quality["passes"] else "未通过"
    lines.extend([
        "", "## ADC 分层与扩展",
        "",
        "中重度修复按源点原始向量到邻居 PQ 码的距离求 Pareto 层。"
        "扩展和 K=40 筛选后，对进入最终剪枝的候选读取原始向量，执行全精确距离剪枝。"
        f"10 万点、删除 1%、精确导航 95% ID Recall@10 的逐 α 5% 门槛{label}。",
        "",
        "| α | 现状展开数 | ADC 展开数 | 变化 |",
        "|---|---:|---:|---:|",
    ])
    for alpha, change in quality["changes"].items():
        a = quality["baseline"]["metrics"][alpha]["expanded"]
        b = quality["simd_adc"]["metrics"][alpha]["expanded"]
        lines.append(f"| {alpha} | {a:.3f} | {b:.3f} | {change:+.2%} |")
    a, b = (quality[n]["audit"]["new_zero_indegree"] for n in ("baseline", "simd_adc"))
    lines.extend([
        "", f"新增零入度 {a} → {b}。", "",
        "按 200 万前 2,000 个删除 ID 回放所得的 DRAM 读请求估算如下。三个文件的读请求是逻辑直接读需求。"
        "比较同时报告现状、单纯合并提交、ADC 分层；单纯合并提交保留了原距离和候选范围。",
        "",
        "| 配置 | 档位 | 拓扑请求/节点 | 坐标请求/节点 | PQ 请求/节点 | 合计请求/节点 | 轮/节点 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for name, row in est.items():
        r = row["update"]
        for tier, label in ((1, "中"), (2, "重")):
            req = by_tier(r, tier, "requests")
            rounds = sum(by_tier(r, tier, "rounds"))
            lines.append(f"| {name} | {label} | {req[0]:.2f} | {req[1]:.2f} | {req[2]:.2f} | "
                         f"{sum(req):.2f} | {rounds:.2f} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    (args.output / "DELETE-TUNING2-REPORT.md").write_text(report(args.output), encoding="utf-8")
