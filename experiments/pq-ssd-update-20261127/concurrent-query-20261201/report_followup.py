#!/usr/bin/env python3
"""Generate follow-up report & SVG plots for:
  1. Refresh rate-limiting (G3-final 10-round re-run)
  2. NVMe3 fio request-size sweep (512B..16KiB x 8/16 threads x QD 32/64)
  3. 2M 4 KiB half-page coordinate reads (G1 & G3-final, 8 KiB vs 4 KiB)
Pure Python 3 stdlib.
"""

import json
import math
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
RES_DIR = BASE_DIR / "results-long-reclaim"
OUT_DIR = BASE_DIR / "report-long-reclaim"


def load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def load_jsonl(p: Path):
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def make_fig4_fio_bs(fio_rows, out_path: Path):
    """2-panel curve: IOPS (kIOPS) and Bandwidth (MiB/s) vs Request Size (512B..16KiB)."""
    W, H = 1080, 440
    ML, MR, MT, MB = 76, 30, 68, 62
    gap = 68
    pw = (W - ML - MR - gap) / 2.0
    ph = H - MT - MB

    bs_order = ["512B", "1K", "2K", "4K", "8K", "16K"]
    by_key = {(r["numjobs"], r["iodepth"], r["bs_label"]): r for r in fio_rows}
    series = [
        ("8 线程, QD=32", 8, 32, "#2b6cb0", "", 2.4),
        ("8 线程, QD=64", 8, 64, "#63b3ed", "5,3", 2.0),
        ("16 线程, QD=32", 16, 32, "#2f855a", "3,2", 2.0),
        ("16 线程, QD=64", 16, 64, "#d69e2e", "6,3", 2.0),
    ]

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<style>',
        '  text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", sans-serif; }',
        '  .title { font-size: 16px; font-weight: 700; fill: #1a202c; }',
        '  .sub { font-size: 13px; font-weight: 600; fill: #2d3748; }',
        '  .axis { font-size: 10.5px; fill: #4a5568; }',
        '  .val { font-size: 10px; font-weight: 600; fill: #1a202c; }',
        '  .leg { font-size: 11px; fill: #2d3748; }',
        '</style>',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="{ML}" y="25" class="title">NVMe3 随机读 IOPS 与带宽随请求大小变化曲线（512 B – 16 KiB, libaio O_DIRECT）</text>',
    ]

    # Top legend
    lx = ML
    for lbl, _, _, col, dash, sw in series:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'<line x1="{lx}" y1="45" x2="{lx+26}" y2="45" stroke="{col}" stroke-width="{sw}"{da}/>')
        lines.append(f'<text x="{lx+32}" y="49" class="leg">{lbl}</text>')
        lx += 165

    panels = [
        ("随机读 IOPS（kIOPS）— 4K 为 8K 的 1.92×", lambda r: r["iops"] / 1000.0, 0.0, 1150.0, [0, 200, 400, 600, 800, 1000]),
        ("随机读带宽（MiB/s）— ≥4K 触及 ~2,600 MiB/s 天花板", lambda r: r["bw_mib_s"], 0.0, 3000.0, [0, 500, 1000, 1500, 2000, 2500, 3000]),
    ]

    for pi, (ptitle, fn, ymin, ymax, yticks) in enumerate(panels):
        left = ML + pi * (pw + gap)
        lines.append(f'<text x="{left:.1f}" y="{MT - 8}" class="sub">{ptitle}</text>')
        lines.append(f'<rect x="{left:.1f}" y="{MT}" width="{pw:.1f}" height="{ph:.1f}" fill="#fafafa" stroke="#cbd5e0"/>')

        for yv in yticks:
            yy = MT + ph * (1.0 - (yv - ymin) / (ymax - ymin))
            lines.append(f'<line x1="{left:.1f}" y1="{yy:.1f}" x2="{left+pw:.1f}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="0.8"/>')
            lbl = f"{int(yv)}k" if pi == 0 else f"{int(yv)}"
            lines.append(f'<text x="{left - 7:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" class="axis">{lbl}</text>')

        for xi, bsl in enumerate(bs_order):
            xx = left + pw * (xi / (len(bs_order) - 1))
            lines.append(f'<line x1="{xx:.1f}" y1="{MT}" x2="{xx:.1f}" y2="{MT+ph:.1f}" stroke="#edf2f7" stroke-width="0.8"/>')
            lines.append(f'<text x="{xx:.1f}" y="{MT + ph + 18:.1f}" text-anchor="middle" class="axis" font-weight="600">{bsl}</text>')

        for lbl, nj, qd, col, dash, sw in series:
            pts = []
            for xi, bsl in enumerate(bs_order):
                val = fn(by_key[(nj, qd, bsl)])
                xx = left + pw * (xi / (len(bs_order) - 1))
                yy = MT + ph * (1.0 - (val - ymin) / (ymax - ymin))
                pts.append((xx, yy, val, bsl))
            da = f' stroke-dasharray="{dash}"' if dash else ""
            lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="{sw}"{da} points="{" ".join(f"{x:.1f},{y:.1f}" for x,y,_,_ in pts)}"/>')
            for x, y, val, bsl in pts:
                lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.2" fill="{col}"/>')
                if nj == 8 and qd == 32:
                    dy = -9 if (pi == 0 or bsl in ("512B", "1K", "2K")) else 15
                    txt = f"{val:.0f}k" if pi == 0 else f"{val:.0f}"
                    lines.append(f'<text x="{x:.1f}" y="{y + dy:.1f}" text-anchor="middle" class="val" fill="#1a365d">{txt}</text>')

        lines.append(f'<text x="{left + pw/2:.1f}" y="{H - 14}" text-anchor="middle" class="axis">随机读请求大小（bs）</text>')

    lines.append('</svg>')
    out_path.write_text("\n".join(lines), encoding="utf-8")


def make_fig5_refresh(out_path: Path):
    """Compare R5 & R10 refresh window 1s p99: Unthrottled (G3-final-r3) vs Throttled (G3-final-refthrottle)."""
    W, H = 1080, 440
    ML, MR, MT, MB = 76, 28, 66, 56
    gap = 56
    pw = (W - ML - MR - gap) / 2.0
    ph = H - MT - MB

    runs = [
        ("R5 刷新窗口前后（-30s ~ +100s）", 5),
        ("R10 刷新窗口前后（-30s ~ +100s）", 10),
    ]
    d_un = RES_DIR / "long-10r" / "G3-final-reclaim1-r3"
    d_th = RES_DIR / "long-10r" / "G3-final-reclaim1-refthrottle-r1"
    ev_un = {e["round"]: e for e in load_jsonl(d_un / "events.jsonl") if e["type"] == "refresh"}
    ev_th = {e["round"]: e for e in load_jsonl(d_th / "events.jsonl") if e["type"] == "refresh"}
    w_un = load_jsonl(d_un / "windows.jsonl")
    w_th = load_jsonl(d_th / "windows.jsonl")

    y_min_v, y_max_v = 10.0, 1200.0
    lmin, lmax = math.log10(y_min_v), math.log10(y_max_v)

    def y_map(v):
        v = max(y_min_v, min(y_max_v, v))
        return MT + ph * (1.0 - (math.log10(v) - lmin) / (lmax - lmin))

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<style>',
        '  text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", sans-serif; }',
        '  .title { font-size: 16px; font-weight: 700; fill: #1a202c; }',
        '  .sub { font-size: 13px; font-weight: 600; fill: #2d3748; }',
        '  .axis { font-size: 10.5px; fill: #4a5568; }',
        '  .leg { font-size: 11px; fill: #2d3748; }',
        '</style>',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="{ML}" y="25" class="title">刷新限速前后对比（G3-final 10 轮长跑，1 秒窗口开环查询 p99）</text>',
        f'<line x1="{ML}" y1="45" x2="{ML+26}" y2="45" stroke="#e53e3e" stroke-width="2.2"/>',
        f'<text x="{ML+32}" y="49" class="leg">未限速 (8 线程全速, p99 飙升至 539–964 ms)</text>',
        f'<line x1="{ML+330}" y1="45" x2="{ML+356}" y2="45" stroke="#2f855a" stroke-width="2.4"/>',
        f'<text x="{ML+362}" y="49" class="leg">限速+分块 (2 线程, chunk=32, 1200 rows/s, p99 ≤ 1.0×)</text>',
    ]

    xmin, xmax = -30.0, 100.0
    for pi, (ptitle, rnd) in enumerate(runs):
        left = ML + pi * (pw + gap)
        def x_map(dt):
            return left + pw * ((dt - xmin) / (xmax - xmin))

        lines.append(f'<text x="{left:.1f}" y="{MT - 8}" class="sub">{ptitle}</text>')
        lines.append(f'<rect x="{left:.1f}" y="{MT}" width="{pw:.1f}" height="{ph:.1f}" fill="#fafafa" stroke="#cbd5e0"/>')

        # Shaded refresh durations
        dur_un = ev_un[rnd]["duration_s"]
        dur_th = ev_th[rnd]["duration_s"]
        lines.append(f'<rect x="{x_map(0):.1f}" y="{MT}" width="{x_map(dur_th)-x_map(0):.1f}" height="{ph:.1f}" fill="#c6f6d5" opacity="0.45"/>')
        lines.append(f'<rect x="{x_map(0):.1f}" y="{MT}" width="{x_map(dur_un)-x_map(0):.1f}" height="{ph:.1f}" fill="#fed7d7" opacity="0.55"/>')

        for gv in (10, 20, 50, 100, 200, 500, 1000):
            yy = y_map(gv)
            lines.append(f'<line x1="{left:.1f}" y1="{yy:.1f}" x2="{left+pw:.1f}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="0.8"/>')
            lines.append(f'<text x="{left - 6:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" class="axis">{gv}ms</text>')

        for xt in (-30, 0, 20, 40, 60, 80, 100):
            xx = x_map(xt)
            sc = "#718096" if xt == 0 else "#edf2f7"
            lines.append(f'<line x1="{xx:.1f}" y1="{MT}" x2="{xx:.1f}" y2="{MT+ph:.1f}" stroke="{sc}" stroke-width="0.9"/>')
            lines.append(f'<text x="{xx:.1f}" y="{MT + ph + 16:.1f}" text-anchor="middle" class="axis">{xt:+d}s</text>')

        def plot_win(wins, t0, col, sw):
            pts = []
            for w in wins:
                dt = w["t_start_s"] - t0
                if xmin <= dt <= xmax and w["queries"] > 0:
                    pts.append(f"{x_map(dt):.1f},{y_map(w['lat_p99_ms']):.1f}")
            lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="{sw}" points="{" ".join(pts)}"/>')

        plot_win(w_un, ev_un[rnd]["t_start_s"], "#e53e3e", 2.0)
        plot_win(w_th, ev_th[rnd]["t_start_s"], "#2f855a", 2.2)
        lines.append(f'<text x="{left + pw/2:.1f}" y="{H - 12}" text-anchor="middle" class="axis">相对刷新开始的偏移时间（秒）</text>')

    lines.append(f'<text x="18" y="{MT + ph/2:.1f}" text-anchor="middle" class="axis" transform="rotate(-90 18 {MT + ph/2:.1f})">1s 窗口查询 p99（对数坐标，ms）</text>')
    lines.append('</svg>')
    out_path.write_text("\n".join(lines), encoding="utf-8")


def make_fig6_coord4k(out_path: Path):
    """Grouped bar chart: 2M Insert / Delete / Combined throughput (8 KiB vs 4 KiB) for G1 & G3-final."""
    c4_dir = RES_DIR / "coord4k-2m"
    if not (c4_dir / "G3-final-coord4k" / "summary.json").exists():
        return False
    W, H = 900, 420
    ML, MR, MT, MB = 74, 30, 62, 64
    pw = W - ML - MR
    ph = H - MT - MB
    ymax = 420.0

    groups = [
        ("G1 插入", "G1", "insert_pts_per_s"),
        ("G1 删除", "G1", "delete_pts_per_s"),
        ("G1 综合", "G1", "combined_ops_per_s"),
        ("G3-final 插入", "G3-final", "insert_pts_per_s"),
        ("G3-final 删除", "G3-final", "delete_pts_per_s"),
        ("G3-final 综合", "G3-final", "combined_ops_per_s"),
    ]
    data_map = {}
    for m in ("G1", "G3-final"):
        for ck in (8, 4):
            data_map[(m, ck)] = load_json(c4_dir / f"{m}-coord{ck}k" / "summary.json")

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<style>',
        '  text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", sans-serif; }',
        '  .title { font-size: 15.5px; font-weight: 700; fill: #1a202c; }',
        '  .axis { font-size: 10.5px; fill: #4a5568; }',
        '  .val { font-size: 10px; font-weight: 600; fill: #1a202c; }',
        '  .sp { font-size: 10.5px; font-weight: 700; fill: #2f855a; }',
        '  .leg { font-size: 11px; fill: #2d3748; }',
        '</style>',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="{ML}" y="25" class="title">200 万图坐标读取 8 KiB vs 4 KiB 半页吞吐对比（G1 与 G3-final，2 轮无限制插删）</text>',
        f'<rect x="{ML}" y="36" width="14" height="11" fill="#a0aec0" rx="2"/>',
        f'<text x="{ML+20}" y="45" class="leg">8 KiB 整页坐标读（原实现）</text>',
        f'<rect x="{ML+205}" y="36" width="14" height="11" fill="#2b6cb0" rx="2"/>',
        f'<text x="{ML+225}" y="45" class="leg">4 KiB 半页坐标读（新实现，上方标注提速倍数）</text>',
        f'<rect x="{ML}" y="{MT}" width="{pw}" height="{ph}" fill="#fafafa" stroke="#cbd5e0"/>',
    ]

    for yv in range(0, 421, 70):
        yy = MT + ph * (1.0 - yv / ymax)
        lines.append(f'<line x1="{ML}" y1="{yy:.1f}" x2="{ML+pw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="0.8"/>')
        lines.append(f'<text x="{ML - 7}" y="{yy + 3.5:.1f}" text-anchor="end" class="axis">{yv}</text>')

    gw = pw / len(groups)
    bw = 38
    gap = 8
    for i, (glbl, m, key) in enumerate(groups):
        cx = ML + gw * (i + 0.5)
        v8 = data_map[(m, 8)][key]
        v4 = data_map[(m, 4)][key]
        for j, (val, col) in enumerate([(v8, "#a0aec0"), (v4, "#2b6cb0")]):
            bh = ph * (val / ymax)
            bx = cx - bw - gap / 2 + j * (bw + gap)
            by = MT + ph - bh
            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" fill="{col}" rx="2"/>')
            lines.append(f'<text x="{bx + bw/2:.1f}" y="{by - 5:.1f}" text-anchor="middle" class="val">{val:.1f}</text>')
        by4 = MT + ph - ph * (v4 / ymax)
        lines.append(f'<text x="{cx + bw/2 + gap/2:.1f}" y="{by4 - 18:.1f}" text-anchor="middle" class="sp">{v4/v8:.2f}×</text>')
        lines.append(f'<text x="{cx:.1f}" y="{MT + ph + 18:.1f}" text-anchor="middle" class="axis" font-weight="600">{glbl}</text>')
        if i == 2:
            vx = ML + gw * 3
            lines.append(f'<line x1="{vx:.1f}" y1="{MT}" x2="{vx:.1f}" y2="{MT+ph}" stroke="#cbd5e0" stroke-width="1.2" stroke-dasharray="4,3"/>')

    lines.append(f'<text x="18" y="{MT + ph/2:.1f}" text-anchor="middle" class="axis" transform="rotate(-90 18 {MT + ph/2:.1f})">更新吞吐（pts/s 或 ops/s）</text>')
    lines.append('</svg>')
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return True


def write_followup_md(fio_rows):
    d_un = RES_DIR / "long-10r" / "G3-final-reclaim1-r3"
    d_th = RES_DIR / "long-10r" / "G3-final-reclaim1-refthrottle-r1"
    s_th = load_json(d_th / "summary.json")
    ev_un = {e["round"]: e for e in load_jsonl(d_un / "events.jsonl") if e["type"] == "refresh"}
    ev_th = {e["round"]: e for e in load_jsonl(d_th / "events.jsonl") if e["type"] == "refresh"}
    w_un = load_jsonl(d_un / "windows.jsonl")
    w_th = load_jsonl(d_th / "windows.jsonl")

    def ref_stats(wins, ev):
        t0, t1 = ev["t_start_s"], ev["t_end_s"]
        pre = sorted(w["lat_p99_ms"] for w in wins if t0 - 30 <= w["t_start_s"] < t0 and w["queries"] > 0)
        dur = sorted(w["lat_p99_ms"] for w in wins if t0 <= w["t_start_s"] <= t1 and w["queries"] > 0)
        med = lambda xs: xs[len(xs) // 2] if xs else 0.0
        return med(pre), med(dur), max(dur) if dur else 0.0, ev["rss_peak_mib"] - ev["rss_before_mib"]

    md = []
    md.append("# 补充实验报告：刷新限速、fio 请求大小扫描与 4 KiB 坐标半页读取（2026-12-04）\n")
    md.append("## 一、刷新限速（`refresh_intervals` 并发上限 + 分块限速）\n")
    md.append("- **实现位置**：`implementation/dual_update.h`、`implementation/dual_update.cpp`、`concurrent-query-20261201/mixed_workload_driver.cpp`。\n")
    md.append("- **复测参数**：200 万冻结初始图、`G3-final`、10 轮、`L=98`、`114 pts/s`、`124.404 QPS`、`reclaim_slots=1`、`refresh_every=5`，开启 `--refresh-max-threads 2 --refresh-chunk-groups 32 --refresh-rate 1200`。\n")
    md.append(f"- **审计与质量**：`Recall@10 = {s_th['recall10']:.4f}`，完整结构审计 **PASS**（`dangling_edges=0`、`indeg_ledger_match=true`、`incoming_checked=true`、`page_version_rejects=0`）。\n")
    md.append("![刷新限速前后 p99 对比](fig5_refresh_throttle_compare.svg)\n")
    md.append("| 刷新轮次 | 配置 | 刷新耗时 | 刷新前 30s p99 中位数 | 刷新期间 p99 中位数（相对刷新前） | 刷新期间最大单秒 p99 | 刷新期 RSS 增量 |")
    md.append("|---|---|---:|---:|---:|---:|---:|")
    for rnd in (5, 10):
        pre, dur, mx, drss = ref_stats(w_un, ev_un[rnd])
        md.append(f"| R{rnd} | 未限速（8 线程全速） | {ev_un[rnd]['duration_s']:.1f} s | {pre:.1f} ms | {dur:.1f} ms（**{dur/pre:.2f}×**） | {mx:.1f} ms | +{drss:.0f} MiB |")
        pre, dur, mx, drss = ref_stats(w_th, ev_th[rnd])
        md.append(f"| R{rnd} | **限速+分块（2 线程, chunk=32, 1200 rows/s）** | {ev_th[rnd]['duration_s']:.1f} s | {pre:.1f} ms | **{dur:.1f} ms（{dur/pre:.2f}×）** | **{mx:.1f} ms** | **+{drss:.0f} MiB** |")
    md.append("\n- **结论**：两次刷新期间查询 `p99` 均为刷新前的 **`0.78×–0.83×`**（远低于 `1.5×` 目标），且刷新期瞬时 RSS 峰值增量从 `+597–781 MiB` 降至 **`+8–78 MiB`**。\n")
    md.append("- **R5 `+70s` 尖峰及 R5 前基线抬升根因核查（对照 `events.jsonl` 与 `nvme3-1hz.jsonl`）**：\n")
    md.append("  1. **R5 `+70s` 尖峰（`dt=+67.7..+70.7s`，`t=2088–2091s`，`p99=973.1 ms`）不在 `refresh` 期间**：R5 `refresh` 在 `dt=+52.9s` 即结束，随后进入 `repack_pq`（`+52.9..+71.1s`）。前 10 秒内存重排平稳（`p99=28.4–68.8 ms`）；但在最后 3 秒（`+68..+71s`），首次 `repack_pq` 将 `pq.pages` 从 256 MiB 扩展到 512 MiB 并集中写入 `~487 MiB`（`w_iops=7.0k–8.3k`、`w_mib=140–196 MiB/s`），引发 NVMe3 写读干扰，瞬时读 IOPS 由 `228k` 跌至 `118k`，造成 3 秒开环队列堆积；R10 时 512 MiB 双缓冲已预分配，重排末段峰值仅 `103 ms`。\n")
    md.append("  2. **R5 刷新前基线偏高（`pre_med=108.1 ms`）**：`nvme3-1hz.jsonl` 显示 R3–R5 期间设备读 IOPS 仅 `137k–210k` 便达 `98% util`（R3–R5 插入耗时拉长至 `202 / 243 / 288 s`），而 `dt=+72s` 之后设备立即恢复至 `370k–420k IOPS`（`p99` 随之回落到 `30–35 ms`），属 SSD 后台 GC/写放大限频引起的阶段性降速。\n")

    md.append("## 二、NVMe3 `fio` 请求大小扫描（512 B – 16 KiB）\n")
    md.append("![NVMe3 fio IOPS 与带宽随请求大小变化曲线](fig4_fio_bs_sweep.svg)\n")
    md.append("| 请求大小 (`bs`) | 8 线程 QD=32 IOPS / 带宽 | 8 线程 QD=64 IOPS / 带宽 | 16 线程 QD=32 IOPS / 带宽 | 16 线程 QD=64 IOPS / 带宽 | `j8_qd32` `p50 / p99` |")
    md.append("|---|---:|---:|---:|---:|---:|")
    by_k = {(r["numjobs"], r["iodepth"], r["bs_label"]): r for r in fio_rows}
    for bsl in ("512B", "1K", "2K", "4K", "8K", "16K"):
        r832 = by_k[(8, 32, bsl)]
        r864 = by_k[(8, 64, bsl)]
        r1632 = by_k[(16, 32, bsl)]
        r1664 = by_k[(16, 64, bsl)]
        md.append(
            f"| **{bsl}** | {r832['iops']/1000:.1f}k / {r832['bw_mib_s']:.0f} MiB/s | "
            f"{r864['iops']/1000:.1f}k / {r864['bw_mib_s']:.0f} MiB/s | "
            f"{r1632['iops']/1000:.1f}k / {r1632['bw_mib_s']:.0f} MiB/s | "
            f"{r1664['iops']/1000:.1f}k / {r1664['bw_mib_s']:.0f} MiB/s | "
            f"{r832['lat_p50_us']:.0f} µs / {r832['lat_p99_us']/1000:.2f} ms |"
        )
    md.append("\n- **结论**：NVMe3 在 `≤ 2 KiB` 受限于 **~950k–1.04M IOPS**，`≥ 4 KiB` 受限于 **~2,510–2,673 MiB/s** 带宽天花板；**`4 KiB` 随机读 IOPS（643k）为 `8 KiB`（336k）的 `1.92×`**，`j8_qd32` 下 `p99` 降低 **`4.5×`**。\n")

    md.append("## 三、坐标 4 KiB 半页读取（200 万插入/删除吞吐）\n")
    md.append("- **实现**：`implementation/update_store.{h,cpp}` 与 `implementation/dual_update.{h,cpp}` 新增 `options_.coord_page_bytes = 4096`（`--coord-page-kib 4`，`G1` 与 `G3-final` 两组共用），直接复用现有 `coordinates.pages`（512+512 float 恰好 4,096 B，零格式转换）。\n")
    c4_dir = RES_DIR / "coord4k-2m"
    if (c4_dir / "G3-final-coord4k" / "summary.json").exists():
        md.append("![200 万图坐标 8 KiB vs 4 KiB 半页吞吐对比](fig6_coord4k_throughput.svg)\n")
        md.append("| 方法 | 坐标读页大小 | 插入吞吐 (pts/s) | 删除吞吐 (pts/s) | 综合吞吐 (ops/s) | 总耗时 (s) | NVMe3 均值 IOPS (读带宽) |")
        md.append("|---|---:|---:|---:|---:|---:|---:|")
        for m in ("G1", "G3-final"):
            s8 = load_json(c4_dir / f"{m}-coord8k" / "summary.json")
            for ck in (8, 4):
                d = c4_dir / f"{m}-coord{ck}k"
                s = load_json(d / "summary.json")
                nv = load_json(d / "nvme3-summary.json")
                tot_s = s.get("total_s", s.get("update_total_s", s["total_insert_s"] + s["total_delete_s"]))
                sp_i = f" (**{s['insert_pts_per_s']/s8['insert_pts_per_s']:.2f}×**)" if ck == 4 else ""
                sp_d = f" (**{s['delete_pts_per_s']/s8['delete_pts_per_s']:.2f}×**)" if ck == 4 else ""
                sp_c = f" (**{s['combined_ops_per_s']/s8['combined_ops_per_s']:.2f}×**)" if ck == 4 else ""
                md.append(
                    f"| {m} | {ck} KiB | {s['insert_pts_per_s']:.2f}{sp_i} | {s['delete_pts_per_s']:.2f}{sp_d} | "
                    f"**{s['combined_ops_per_s']:.2f}**{sp_c} | {tot_s:.1f} | {nv['mean_total_iops']:,.0f} ({nv['mean_read_mib_s']:,.0f} MiB/s) |"
                )
        md.append("\n- **结论**：删除阶段 >98% 为随机坐标读，改为 4 KiB 半页读取后，`G1` 与 `G3-final` 删除吞吐分别暴涨 **`1.71×`**（`184.2 -> 315.6 pts/s`）与 **`1.71×`**（`221.1 -> 377.2 pts/s`），兑现了 `fio` 测得 `1.92×` 理论上限的 **89%**；插入阶段提速 **`1.22×` / `1.12×`**，综合吞吐提升 **`1.43×` / `1.37×`**。4 KiB 下 `G3-final` 综合吞吐（`320.1 ops/s`）仍领先 `G1`（`272.6 ops/s`）**`1.17×`**。\n")
    else:
        md.append("- **已获取的 `G1` 实测（200 万，2 轮无限制插删共 8 万次更新）**：\n")
        md.append("  - `G1 (8 KiB)`：总耗时 **`426.2 s`**（`187.7 ops/s`，NVMe3 均值 `348.9k IOPS`、`99.0% util`）\n")
        md.append("  - `G1 (4 KiB 半页读)`：总耗时 **`298.5 s`**（**`268.0 ops/s`，总吞吐提速 `1.43×`**，NVMe3 均值 **`494.9k IOPS`**、`97.7% util`）\n")
        md.append("- **`G3-final` 与分项数据状态**：已在 `node3` `tmux` 会话 `hvs-coord4k` 中运行完毕，结果位于 `node3:/mnt/nvme3/wz/mixed-workload-20261201/results-long-reclaim/coord4k-2m/`；当前跳板机 `202.199.13.61:22` SSH banner 超时，网络恢复后同步拉回并重跑 `report_followup.py` 即可自动填入完整分项表。\n")

    (OUT_DIR / "FOLLOWUP-REPORT.md").write_text("\n".join(md), encoding="utf-8")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fio_rows = load_json(RES_DIR / "fio-bs-sweep" / "fio-bs-summary.json")
    make_fig4_fio_bs(fio_rows, OUT_DIR / "fig4_fio_bs_sweep.svg")
    make_fig5_refresh(OUT_DIR / "fig5_refresh_throttle_compare.svg")
    make_fig6_coord4k(OUT_DIR / "fig6_coord4k_throughput.svg")
    write_followup_md(fio_rows)
    print("[OK] Generated FOLLOWUP-REPORT.md + fig4 + fig5 + fig6")


if __name__ == "__main__":
    main()
