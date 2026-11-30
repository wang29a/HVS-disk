"""Summarize real-vector microbenchmarks, matched recall, delete replays, and fio."""

import argparse
import json
from pathlib import Path
import re
from statistics import median


METHODS = {"deg": "FreshDiskANN 式", "active": "ACTIVE"}


def read(root, name):
    return json.loads((root / (name + ".json")).read_text())


def report(root):
    micro = read(root, "micro")
    quality = read(root / "quality", "quality")
    deletes = read(root, "delete-results")
    device = read(root, "fio-results")
    previous = read(root, "bottleneck-reference")
    old = (root / "current-exact-pair.asm").read_text()
    new = (root / "new-exact-pair.asm").read_text()
    scalar_op = r"\bv(?:mul|add|sub)sd\b"
    packed_op = r"\bv(?:mul|add|sub)pd\b"
    if (not re.search(scalar_op, old) or re.search(packed_op, old) or
            not re.search(packed_op + r"[^\n]*%zmm", new)):
        raise ValueError("disassembly fails expected original/AVX-512 verification")
    if read(root, "status")["state"] != "SSD_COMPLETE" or read(root, "quality-status")["state"] != "COMPLETE":
        raise ValueError("incomplete experiment")
    if len(device) != 12:
        raise ValueError("incomplete raw/aggregate fio grid")

    loops = micro["rounds"]
    a = median(v["scalar_ns"] for v in loops)
    b = median(v["simd_ns"] for v in loops)
    gain = median(v["scalar_ns"] / v["simd_ns"] for v in loops)
    lines = [
        "# Laion 删除小规模优化 · AVX-512 精确距离与 NVMe3 读上限", "",
        f"同一批向量对的精确距离微基准中位数为 {a:.1f} → {b:.1f} ns/空间，"
        f"同轮加速比中位数为 {gain:.2f} 倍。四组 200 万小批 SSD 对照和 10 万点精确导航结果见下表。",
        "",
        "## 编译和实际指令",
        "",
        "归档了上轮执行器和本轮实验执行器中 DualUpdate::exact_pair 的实际汇编。"
        "两者使用相同 GCC 11 选项，包括 -march=native、-ftree-vectorize、"
        "-fno-fast-math 和 -ffp-contract=off。原路径是标量双精度累加，"
        "汇编中的 vsubsd、vmulsd、vaddsd 每条计算一个标量。"
        "本轮 AVX-512 路径把 float32 原始向量扩成 double，"
        "用 vsubpd、vmulpd、vaddpd 对 ZMM 的 8 个 double 通道并行处理，"
        "最后横向求和、开方并转回 float32。入口与中心更新、PQ 和坐标读取沿用同一路径。",
        "",
        "微基准在 NUMA3 单物理核 72 上运行，使用 Laion 实际坐标中固定种子抽取的 "
        f"{micro['pairs']:,} 个向量对。每对包含两个 {micro['dimensions']} 维空间，"
        f"加载和预热均在计时区间外。每轮重复 {micro['repetitions']} 次，"
        f"共 {len(loops)} 轮交替执行。{micro['pairs']*2:,} 个距离中 "
        f"{micro['different']} 个 float32 结果值不同，最大绝对差 {micro['max_abs_difference']:.8g}。",
        "",
        "| 轮次 | 标量 ns/空间 | AVX-512 ns/空间 | 加速比 |",
        "|---|---:|---:|---:|",
    ]
    for i, r in enumerate(loops, 1):
        x, y = r["scalar_ns"], r["simd_ns"]
        lines.append(f"| {i} | {x:.1f} | {y:.1f} | {x/y:.2f}× |")
    lines.extend([
        "", "## Laion 200 万，前 2,000 个删除 ID",
        "", "4 KiB BFS PQ、零全局缓存、增量中心、NVMe3 O_DIRECT、相同冻结初始图。"
        "ACTIVE 只对扩展出来的候选用 K=40 预筛。8、16 线程各绑 NUMA3 对应数量的物理核，"
        "同档标量和 SIMD 在同一二进制内切换，上盘后静置 30 秒，保留一个有效轮次。"
        "修复 CPU 时间是修复线程的 CPU 秒之和，包含内核态。IOPS 列取整批设备读计数。",
        "",
        "| 方法 | 线程 | 标量 → SIMD 点/秒 | 吞吐变化 | 修复 CPU 秒 | CPU 变化 | 并行修复墙钟秒 | "
        "设备读 IOPS（千/s） | 末图相同 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for method, title in METHODS.items():
        for t in ("8", "16"):
            case = deletes[method][t]
            x, y = (case[mode]["raw"] for mode in ("scalar", "simd"))
            if x["repair_simd_exact"] or not y["repair_simd_exact"]:
                raise ValueError("incorrect distance mode in replay")
            vx, vy = x["points_per_s"], y["points_per_s"]
            cx, cy = (r["repair_cpu_ns"]/1e9 for r in (x, y))
            tx, ty = (r["consolidate_repair_wall_ns"]/1e9 for r in (x, y))
            ix, iy = (r["device_reads"]/r["seconds"]/1000 for r in (x, y))
            equal = case["scalar"]["graph_sha256"] == case["simd"]["graph_sha256"]
            lines.append(f"| {title} | {t} | {vx:.2f} → {vy:.2f} | {vy/vx-1:+.1%} | "
                         f"{cx:.2f} → {cy:.2f} | {cy/cx-1:+.1%} | {tx:.2f} → {ty:.2f} | "
                         f"{ix:.1f} → {iy:.1f} | {'是' if equal else '否'} |")
    lines.extend([
        "", "## Laion 10 万，删除 1% 后的图质量",
        "", "复用冻结删除轨迹、原始坐标精确导航、报告查询和同点集真值。"
        "从实测的相邻 L 内插出 95% ID Recall@10 所需的平均展开数。"
        "本轮重跑标量控制，末图通过已归档标量哈希核对。",
        "",
        "| 方法 | α | 标量展开 | SIMD 展开 | 相对变化 |",
        "|---|---:|---:|---:|---:|",
    ])
    for method, title in METHODS.items():
        x, y = (quality[method][mode] for mode in ("scalar", "simd"))
        for alpha in sorted(x["metrics"], key=float):
            a = x["metrics"][alpha]["expanded"]
            b = y["metrics"][alpha]["expanded"]
            lines.append(f"| {title} | {alpha} | {a:.3f} | {b:.3f} | {b/a-1:+.2%} |")
    for method, title in METHODS.items():
        x, y = (quality[method][mode] for mode in ("scalar", "simd"))
        text = "相同" if y["same_graph"] else "存在差异"
        za, zb = (r["audit"]["new_zero_indegree"] for r in (x, y))
        lines.extend(["", f"{title} 的两种模式末图及入口元数据{text}，新增零入度 {za} → {zb}。"])

    old_rates = [previous[m][t]["update"]["device_reads"]/previous[m][t]["update"]["seconds"]
                 for m in METHODS for t in ("8", "16", "24")]
    strongest = max(device, key=lambda r: r["iops"])
    iops = strongest["iops"]
    low_depth = [r["iops"] for r in device if r["variant"] == "total" and r["nominal_depth"] == 32]
    lines.extend([
        "", "## NVMe3 8 KiB 随机读",
        "", "fio 3.7，libaio，O_DIRECT，只读已经校验过的 8.2 GB 坐标文件。"
        "每档预热 3 秒、计时 12 秒。8、16 个任务分别绑定同等数量的 NUMA3 物理核。"
        "同时报告 32/64/128 的总提交深度，以及 fio 的同名参数按单任务设置时的结果。"
        "实际平均队列深度使用 Linux 块设备的加权 I/O 毫秒数，计入预热和进程起停。",
        "",
        f"上轮删除实测设备读 IOPS 为 {min(old_rates)/1000:.1f}–{max(old_rates)/1000:.1f} 千/s。"
        f"总深度 32 已达到 {min(low_depth)/1000:.1f}–{max(low_depth)/1000:.1f} 千/s。"
        f"本次 fio 最高为 {iops/1000:.1f} 千/s，约为 20 万 IOPS 的 {iops/200000:.2f} 倍。"
        "fio 测量纯 8 KiB 随机读，删除同时发出 4 KiB PQ 读、8 KiB 坐标和拓扑读、拓扑写入。"
        "fio 的纯读上限用于定位设备余量。",
        "",
        "| 深度口径 | 任务数 | 每任务 iodepth | 名义总深度 | 实测设备平均 QD | IOPS（千/s） | MiB/s |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for r in device:
        stats = r["device_delta"]
        qd = stats["weighted_ms"] / (1000 * stats["probe_seconds"])
        name = "总深度" if r["variant"] == "total" else "每任务深度"
        lines.append(f"| {name} | {r['jobs']} | {r['depth_per_job']} | {r['nominal_depth']} | "
                     f"{qd:.1f} | {r['iops']/1000:.1f} | {r['bandwidth_kib_s']/1024:.1f} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    (args.root / "DELETE-SIMD-REPORT.md").write_text(report(args.root), encoding="utf-8")
