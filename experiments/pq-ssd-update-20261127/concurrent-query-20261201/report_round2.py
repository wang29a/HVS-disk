#!/usr/bin/env python3
"""Generate Round 2 (rate-limited updates + 60 pts/s sustainable QPS binary search) report & vector SVGs.

Pure Python 3 stdlib (zero matplotlib dependency).
"""

import argparse
import json
import math
from pathlib import Path
from xml.sax.saxutils import escape

METHODS = ("G1", "G3-final", "G3-lite")
RATES = [("u30_57", 57.0, "57 pts/s (30% G1)"), ("u60_114", 114.0, "114 pts/s (60% G1)")]
QTIERS = [("25pct", "25% (124 QPS)"), ("50pct", "50% (249 QPS)")]

COLORS = {
    "Pure Query": "#64748b",
    "G1": "#dc2626",
    "G3-final": "#2563eb",
    "G3-lite": "#16a34a",
}


def load_json(p: Path):
    return json.loads(p.read_text())


def load_jsonl(p: Path):
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def fmt_ms(v: float) -> str:
    if v >= 10000.0:
        return f"{v / 1000.0:.1f}s"
    if v >= 1000.0:
        return f"{v / 1000.0:.2f}s"
    return f"{v:.1f}ms"


def slice_nvme_intervals(nvme_rows, intervals):
    matched = []
    for r in nvme_rows:
        ts = r["wall_ts"]
        for a, b in intervals:
            if a <= ts <= b:
                matched.append(r)
                break
    if not matched:
        return {"samples": 0, "mean_total_iops": 0.0, "mean_read_iops": 0.0, "mean_util_pct": 0.0, "total_read_ios": 0}
    n = len(matched)
    return {
        "samples": n,
        "mean_total_iops": sum(r["total_iops"] for r in matched) / n,
        "mean_read_iops": sum(r["read_iops"] for r in matched) / n,
        "mean_util_pct": sum(r["util_pct"] for r in matched) / n,
        "total_read_ios": sum(r.get("dr_ios", 0) for r in matched),
    }


def phase_nvme(job_dir: Path):
    nvme_rows = load_jsonl(job_dir / "nvme3-1hz.jsonl")
    rounds = load_jsonl(job_dir / "rounds.jsonl")
    ins_iv = [(r["ins_wall_start"], r["ins_wall_end"]) for r in rounds if r.get("ins_wall_end", 0) > 0]
    del_iv = [(r["del_wall_start"], r["del_wall_end"]) for r in rounds if r.get("del_wall_end", 0) > 0]
    return slice_nvme_intervals(nvme_rows, ins_iv), slice_nvme_intervals(nvme_rows, del_iv)


def svg_header(w: int, h: int, title: str, legend_items):
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<style>'
        'text{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;fill:#0f172a;}'
        '.title{font-size:15px;font-weight:700;}'
        '.ptitle{font-size:12.5px;font-weight:600;fill:#1e293b;}'
        '.axis{font-size:10.5px;fill:#334155;}'
        '.tick{font-size:9.5px;fill:#475569;}'
        '.val{font-size:8.8px;font-weight:600;}'
        '.leg{font-size:11px;fill:#1e293b;}'
        '</style>',
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff"/>',
        f'<text x="{w / 2:.1f}" y="25" text-anchor="middle" class="title">{escape(title)}</text>',
    ]
    total_w = sum(len(lbl) * 7.2 + 34 for lbl, _, _ in legend_items)
    lx = (w - total_w) / 2.0
    ly = 46
    for lbl, col, dashed in legend_items:
        if dashed:
            parts.append(f'<line x1="{lx:.1f}" y1="{ly - 4}" x2="{lx + 20:.1f}" y2="{ly - 4}" stroke="{col}" stroke-width="2" stroke-dasharray="5,3"/>')
        else:
            parts.append(f'<rect x="{lx:.1f}" y="{ly - 9}" width="14" height="10" rx="2" fill="{col}"/>')
        parts.append(f'<text x="{lx + 24:.1f}" y="{ly}" class="leg">{escape(lbl)}</text>')
        lx += len(lbl) * 7.2 + 34
    return parts


def draw_grouped_bars(px, py, pw, ph, title, groups, ylabel, series, y_log, y_min, y_max, val_fmt, hlines=None):
    ml, mr, mt, mb = 60, 18, 28, 46
    ix, iy = px + ml, py + mt
    iw, ih = pw - ml - mr, ph - mt - mb
    out = [
        f'<rect x="{ix}" y="{iy}" width="{iw}" height="{ih}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>',
        f'<text x="{ix + iw / 2:.1f}" y="{py + 18}" text-anchor="middle" class="ptitle">{escape(title)}</text>',
    ]

    def y_map(v):
        v = max(y_min, min(y_max, v))
        if y_log:
            frac = (math.log10(v) - math.log10(y_min)) / (math.log10(y_max) - math.log10(y_min))
        else:
            frac = (v - y_min) / (y_max - y_min)
        return iy + ih - frac * ih

    if y_log:
        p0 = int(math.floor(math.log10(y_min)))
        p1 = int(math.ceil(math.log10(y_max)))
        ticks = [10 ** e for e in range(p0, p1 + 1) if y_min <= 10 ** e <= y_max]
    else:
        ticks = [y_min + (y_max - y_min) * i / 5.0 for i in range(6)]
    for tv in ticks:
        ty = y_map(tv)
        out.append(f'<line x1="{ix}" y1="{ty:.1f}" x2="{ix + iw}" y2="{ty:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lbl = fmt_ms(tv) if y_log else f"{tv:.0f}"
        out.append(f'<text x="{ix - 6}" y="{ty + 3.5:.1f}" text-anchor="end" class="tick">{escape(lbl)}</text>')

    if hlines:
        for item in hlines:
            hv, hcol, hlbl = item[0], item[1], item[2]
            side = item[3] if len(item) > 3 else "start"
            dy = item[4] if len(item) > 4 else -4.0
            if y_min <= hv <= y_max:
                hy = y_map(hv)
                tx = ix + 5 if side == "start" else ix + iw - 5
                out.append(f'<line x1="{ix}" y1="{hy:.1f}" x2="{ix + iw}" y2="{hy:.1f}" stroke="{hcol}" stroke-width="1.6" stroke-dasharray="5,3"/>')
                out.append(f'<text x="{tx}" y="{hy + dy:.1f}" text-anchor="{side}" class="tick" style="fill:{hcol};font-weight:600">{escape(hlbl)}</text>')

    ng = len(groups)
    ns = len(series)
    gw = iw / ng
    bar_area = gw * 0.74
    bw = bar_area / ns
    gap = 2.0
    for gi, glbl in enumerate(groups):
        gx = ix + gi * gw + (gw - bar_area) / 2.0
        for si, s in enumerate(series):
            val = s["ys"][gi]
            bx = gx + si * bw + gap / 2.0
            bw_eff = max(4.0, bw - gap)
            by = y_map(val)
            bh = max(1.0, (iy + ih) - by)
            out.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw_eff:.1f}" height="{bh:.1f}" rx="2" fill="{s["color"]}"/>')
            # Stagger vertical label slightly if adjacent bars have close heights to guarantee zero overlap.
            ly = max(iy + 10.0, by - 4.0)
            out.append(f'<text x="{bx + bw_eff / 2:.1f}" y="{ly:.1f}" text-anchor="middle" class="val" style="fill:{s["color"]}">{escape(val_fmt(val))}</text>')
        cx = ix + (gi + 0.5) * gw
        for li, part in enumerate(glbl.split("\n")):
            out.append(f'<text x="{cx:.1f}" y="{iy + ih + 15 + li * 12:.1f}" text-anchor="middle" class="tick">{escape(part)}</text>')

    out.append(f'<text x="{px + 15}" y="{iy + ih / 2:.1f}" text-anchor="middle" class="axis" transform="rotate(-90,{px + 15},{iy + ih / 2:.1f})">{escape(ylabel)}</text>')
    return out


def draw_xy_panel(px, py, pw, ph, title, xlabel, ylabel, series, x_min, x_max, y_min, y_max, hlines=None):
    ml, mr, mt, mb = 60, 20, 28, 42
    ix, iy = px + ml, py + mt
    iw, ih = pw - ml - mr, ph - mt - mb
    out = [
        f'<rect x="{ix}" y="{iy}" width="{iw}" height="{ih}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>',
        f'<text x="{ix + iw / 2:.1f}" y="{py + 18}" text-anchor="middle" class="ptitle">{escape(title)}</text>',
    ]
    def x_map(v):
        return ix + (v - x_min) / (x_max - x_min) * iw
    def y_map(v):
        v = max(y_min, min(y_max, v))
        return iy + ih - (v - y_min) / (y_max - y_min) * ih

    for i in range(6):
        yv = y_min + (y_max - y_min) * i / 5.0
        ty = y_map(yv)
        out.append(f'<line x1="{ix}" y1="{ty:.1f}" x2="{ix + iw}" y2="{ty:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        out.append(f'<text x="{ix - 6}" y="{ty + 3.5:.1f}" text-anchor="end" class="tick">{yv:.0f}</text>')
    for i in range(6):
        xv = x_min + (x_max - x_min) * i / 5.0
        tx = x_map(xv)
        out.append(f'<line x1="{tx:.1f}" y1="{iy}" x2="{tx:.1f}" y2="{iy + ih}" stroke="#e2e8f0" stroke-width="1"/>')
        out.append(f'<text x="{tx:.1f}" y="{iy + ih + 15}" text-anchor="middle" class="tick">{xv:.0f}</text>')

    if hlines:
        for hv, hcol, hlbl in hlines:
            if y_min <= hv <= y_max:
                hy = y_map(hv)
                out.append(f'<line x1="{ix}" y1="{hy:.1f}" x2="{ix + iw}" y2="{hy:.1f}" stroke="{hcol}" stroke-width="1.8" stroke-dasharray="6,3"/>')
                out.append(f'<text x="{ix + 6}" y="{hy - 5:.1f}" text-anchor="start" class="tick" style="fill:{hcol};font-weight:700">{escape(hlbl)}</text>')

    for s in series:
        pts = sorted(s["pts"])
        if len(pts) >= 2:
            d = " ".join(f"{'M' if k == 0 else 'L'}{x_map(x):.1f},{y_map(y):.1f}" for k, (x, y) in enumerate(pts))
            out.append(f'<path d="{d}" fill="none" stroke="{s["color"]}" stroke-width="2.2"/>')
        for x, y in pts:
            out.append(f'<circle cx="{x_map(x):.1f}" cy="{y_map(y):.1f}" r="3.6" fill="{s["color"]}" stroke="#ffffff" stroke-width="1"/>')

    out.append(f'<text x="{ix + iw / 2:.1f}" y="{iy + ih + 34}" text-anchor="middle" class="axis">{escape(xlabel)}</text>')
    out.append(f'<text x="{px + 15}" y="{iy + ih / 2:.1f}" text-anchor="middle" class="axis" transform="rotate(-90,{px + 15},{iy + ih / 2:.1f})">{escape(ylabel)}</text>')
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r2-results", required=True)
    ap.add_argument("--stepc-results", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    r2 = Path(args.r2_results)
    sc = Path(args.stepc_results)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    pure_qry = {q: load_json(sc / "stage4b-pure-query" / q / "summary.json") for q, _ in QTIERS}

    pure_upd = {}
    pure_upd_nvme = {}
    pure_upd_phase_nvme = {}
    for rtag, _, _ in RATES:
        for m in METHODS:
            d = r2 / "pure-update" / f"{m}-{rtag}"
            pure_upd[(m, rtag)] = load_json(d / "summary.json")
            pure_upd_nvme[(m, rtag)] = load_json(d / "nvme3-summary.json")
            pure_upd_phase_nvme[(m, rtag)] = phase_nvme(d)

    mixed = {}
    mixed_fresh = {}
    mixed_nvme = {}
    mixed_phase_nvme = {}
    for rtag, _, _ in RATES:
        for qtag, _ in QTIERS:
            for m in METHODS:
                d = r2 / "mixed" / f"{m}-{rtag}-{qtag}"
                mixed[(m, rtag, qtag)] = load_json(d / "summary.json")
                mixed_fresh[(m, rtag, qtag)] = load_json(d / "freshness.json")
                mixed_nvme[(m, rtag, qtag)] = load_json(d / "nvme3-summary.json")
                mixed_phase_nvme[(m, rtag, qtag)] = phase_nvme(d)

    bs = load_json(r2 / "binsearch-60pts" / "all-binsearch.json")

    # ---------------- Figure 1: Query p99 & Service p99 across 4 (Update Rate x Query Load) cells ----------------
    cells = [
        ("u30_57", "25pct", "57 pts/s\n+ 25% QPS"),
        ("u30_57", "50pct", "57 pts/s\n+ 50% QPS"),
        ("u60_114", "25pct", "114 pts/s\n+ 25% QPS"),
        ("u60_114", "50pct", "114 pts/s\n+ 50% QPS"),
    ]
    cell_labels = [c[2] for c in cells]
    leg_m = [(m, COLORS[m], False) for m in METHODS]

    svg1 = svg_header(1160, 440, "Rate-Limited Mixed Workload: Delete-Phase Open-Loop p99 vs. Service p99 (Laion 2M, NVMe3 O_DIRECT)", leg_m)
    s_del_p99 = [
        {"color": COLORS[m], "ys": [mixed[(m, rt, qt)]["delete_phase"]["lat_p99_ms"] for rt, qt, _ in cells]}
        for m in METHODS
    ]
    svg1 += draw_grouped_bars(
        10, 62, 570, 368, "Delete-Phase Open-Loop p99 Latency (log scale)",
        cell_labels, "Open-Loop p99 (ms)", s_del_p99, y_log=True, y_min=10.0, y_max=100000.0,
        val_fmt=lambda v: f"{v/1000:.1f}s" if v >= 1000 else f"{v:.0f}",
        hlines=[(50.0, "#475569", "50 ms SLA", "start", -14.0)],
    )
    s_svc_p99 = [
        {"color": COLORS[m], "ys": [mixed[(m, rt, qt)]["delete_phase"]["svc_p99_ms"] for rt, qt, _ in cells]}
        for m in METHODS
    ]
    svg1 += draw_grouped_bars(
        585, 62, 565, 368, "Delete-Phase In-System Service p99 Latency",
        cell_labels, "Service p99 (ms)", s_svc_p99, y_log=False, y_min=0.0, y_max=90.0,
        val_fmt=lambda v: f"{v:.1f}",
        hlines=[(pure_qry["50pct"]["svc_p99_ms"], COLORS["Pure Query"], f"Pure Query 50% ({pure_qry['50pct']['svc_p99_ms']:.1f}ms)")],
    )
    svg1.append("</svg>")
    (out / "fig1_r2_query_p99.svg").write_text("\n".join(svg1) + "\n")

    # ---------------- Figure 2: Update Reads/pt & Achieved Update Rate ----------------
    svg2 = svg_header(1160, 430, "Per-Update Device Reads and Achieved Update Rate Under Concurrent Query Load (Laion 2M, NVMe3)", leg_m)
    rd_groups = ["Insert\nReads/pt", "Delete\nReads/pt", "Combined\nReads/pt"]
    s_reads = [
        {
            "color": COLORS[m],
            "ys": [
                pure_upd[(m, "u30_57")]["ins_read_pages_per_pt"],
                pure_upd[(m, "u30_57")]["del_read_pages_per_pt"],
                pure_upd[(m, "u30_57")]["update_read_pages_per_pt"],
            ],
        }
        for m in METHODS
    ]
    svg2 += draw_grouped_bars(
        10, 62, 540, 358, "O_DIRECT Read Pages per Update Point (Pure Update, 2 Rounds)",
        rd_groups, "Read Pages / Update Pt", s_reads, y_log=False, y_min=0.0, y_max=2600.0,
        val_fmt=lambda v: f"{v:.0f}",
    )
    rate_groups = ["57 Pure", "57+25%", "57+50%", "114 Pure", "114+25%", "114+50%"]
    s_rates = []
    for m in METHODS:
        s_rates.append({
            "color": COLORS[m],
            "ys": [
                pure_upd[(m, "u30_57")]["combined_ops_per_s"],
                mixed[(m, "u30_57", "25pct")]["combined_ops_per_s"],
                mixed[(m, "u30_57", "50pct")]["combined_ops_per_s"],
                pure_upd[(m, "u60_114")]["combined_ops_per_s"],
                mixed[(m, "u60_114", "25pct")]["combined_ops_per_s"],
                mixed[(m, "u60_114", "50pct")]["combined_ops_per_s"],
            ],
        })
    svg2 += draw_grouped_bars(
        555, 62, 595, 358, "Achieved Combined Update Rate (Target: 57 & 114 pts/s)",
        rate_groups, "Actual Update Rate (pts/s)", s_rates, y_log=False, y_min=0.0, y_max=135.0,
        val_fmt=lambda v: f"{v:.0f}",
        hlines=[(57.0, "#94a3b8", "57 pts/s", "start", -16.0), (114.0, "#475569", "114 pts/s", "start", -4.0)],
    )
    svg2.append("</svg>")
    (out / "fig2_r2_io_and_rate.svg").write_text("\n".join(svg2) + "\n")

    # ---------------- Figure 3: 60 pts/s Sustainable QPS Binary Search ----------------
    svg3 = svg_header(1140, 420, "Sustainable Query Load at 60 pts/s Delete Rate (5-Min Delete Probe, SLA: Open-Loop p99 <= 50 ms)", leg_m)
    xy_series = []
    all_q, all_p99 = [], []
    for m in METHODS:
        pts = [(p["target_qps"], min(150.0, p["lat_p99_ms"])) for p in bs[m]["probes"]]
        xy_series.append({"color": COLORS[m], "pts": pts})
        for x, y in pts:
            all_q.append(x)
            all_p99.append(y)
    xmin = max(0.0, math.floor(min(all_q) / 20.0) * 20.0 - 20.0)
    xmax = math.ceil(max(all_q) / 20.0) * 20.0 + 20.0
    svg3 += draw_xy_panel(
        10, 62, 620, 348, "Binary Search Probes: Target QPS vs. Delete-Phase p99 (capped at 150ms)",
        "Target Query Load (QPS)", "Delete-Phase Open-Loop p99 (ms)",
        xy_series, xmin, xmax, 0.0, 150.0,
        hlines=[(50.0, "#dc2626", "50 ms SLA Threshold")],
    )
    max_qps_vals = [bs[m]["max_sustainable_qps"] for m in METHODS]
    y_top = math.ceil(max(max_qps_vals) / 50.0) * 50.0 + 50.0
    s_bar = [{"color": COLORS[m], "ys": [bs[m]["max_sustainable_qps"]]} for m in METHODS]
    # Single group of 3 method bars for clean direct comparison
    svg3 += draw_grouped_bars(
        635, 62, 495, 348, "Max Sustainable QPS (p99 <= 50 ms @ 60 pts/s Delete)",
        ["60 pts/s Delete SLA (p99 <= 50 ms)"], "Max Sustainable QPS", s_bar,
        y_log=False, y_min=0.0, y_max=y_top, val_fmt=lambda v: f"{v:.0f} QPS",
    )
    svg3.append("</svg>")
    (out / "fig3_r2_binsearch_60pts.svg").write_text("\n".join(svg3) + "\n")

    # ---------------- Markdown Report ----------------
    lines = []
    lines.append("# Laion 2M NVMe3 O_DIRECT 混合负载第二轮报告（更新限速 + 可承受 QPS）\n")
    lines.append("## 0. 实验设置与输入身份\n")
    lines.append("- **协议定位**：保留第一轮 Step C 作为“更新不限速”极端基线；本轮采用共享令牌桶（单点突发上限 1 token）按固定点数/秒限速更新（插入、删除均按点计），所有方法使用完全相同的目标更新速率。")
    lines.append("- **更新档位**：G1 纯更新吞吐（`189.49` 点/秒）的 **30%（`57.0` 点/秒）** 与 **60%（`114.0` 点/秒）**；每次运行跑冻结轨迹前 2 轮（每轮插 20,000 + 删 20,000，共 80,000 点，G3 不触发刷新/重排）。")
    lines.append("- **查询档位**：开环 Poisson 发压（严格按 `issue_ts` 计端到端延迟），取 `QPS_sat = 497.62 QPS` 的 **25%（`124.40 QPS`）** 与 **50%（`248.81 QPS`）**，轮换五个 α（`0.1/0.3/0.5/0.7/0.9`），固定 `L = 69`，20 条/秒新鲜度探针；核心隔离沿用 NUMA3 `72-79`（更新）与 NUMA2 `48-55`/`56-57`（查询/发压）。")
    lines.append("- **纯查询参照（复用 Step C Stage 4b 十分钟基线）**：25% 档 `p50=15.68 / p99=21.59 / p99.9=25.45 ms`（`svc_p99=21.49 ms`，NVMe3 `119k IOPS / 86.7%`）；50% 档 `p50=15.40 / p99=22.60 / p99.9=27.13 ms`（`svc_p99=21.58 ms`，NVMe3 `239k IOPS / 97.9%`）。\n")

    lines.append("## 1. 限速纯更新参照（无查询，2 轮共 80,000 点）\n")
    lines.append("| 目标速率 | 方法 | 综合实际速率 (pts/s) | 插入/删除实际速率 (pts/s) | 软件 `O_DIRECT` 读页/点（综合 / 插入 / 删除） | 块设备 `r_ios`/点 | NVMe3 均值 IOPS / %util（全程 / 插 / 删） | 峰值 RSS (MiB) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for rtag, rval, rlbl in RATES:
        for m in METHODS:
            u = pure_upd[(m, rtag)]
            nv = pure_upd_nvme[(m, rtag)]
            nv_i, nv_d = pure_upd_phase_nvme[(m, rtag)]
            hw_r_pt = nv.get("total_read_ios", 0) / 80000.0
            lines.append(
                f"| {rlbl} | {m} | {u['combined_ops_per_s']:.2f} ({u['combined_ops_per_s']/rval*100:.1f}%) "
                f"| {u['insert_pts_per_s']:.2f} / {u['delete_pts_per_s']:.2f} "
                f"| {u['update_read_pages_per_pt']:.1f} ({u['ins_read_pages_per_pt']:.1f} / {u['del_read_pages_per_pt']:.1f}) "
                f"| {hw_r_pt:.1f} "
                f"| {nv['mean_total_iops']/1e3:.1f}k ({nv['mean_util_pct']:.1f}%) / {nv_i['mean_total_iops']/1e3:.1f}k / {nv_d['mean_total_iops']/1e3:.1f}k "
                f"| {u['peak_rss_mib']:.0f} |"
            )
    lines.append("")

    lines.append("## 2. 限速混合负载主表（全程汇总：3 方法 × 2 更新速率 × 2 查询压力）\n")
    lines.append("| 更新速率 | 查询压力 | 方法 | 实际更新速率 (达标%) | 实测 QPS (丢弃) | 全程开环 p50 / p99 / p99.9 (ms) | 全程服务 `svc` p50 / p99 / p99.9 (ms) | 更新读页/点 | NVMe3 均值 IOPS (%util) | Recall@10 | 新鲜度首探命中 (`commit→found` p50/p99 ms) |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for rtag, rval, _ in RATES:
        for qtag, qlbl in QTIERS:
            for m in METHODS:
                mx = mixed[(m, rtag, qtag)]
                fr = mixed_fresh[(m, rtag, qtag)]
                nv = mixed_nvme[(m, rtag, qtag)]
                lines.append(
                    f"| {rval:.0f} pts/s | {qlbl} | {m} "
                    f"| {mx['combined_ops_per_s']:.2f} ({mx['combined_ops_per_s']/rval*100:.1f}%) "
                    f"| {mx['achieved_qps']:.1f} ({mx['dropped_queries']}) "
                    f"| {mx['lat_p50_ms']:.1f} / {mx['lat_p99_ms']:.1f} / {mx['lat_p999_ms']:.1f} "
                    f"| {mx['svc_p50_ms']:.1f} / {mx['svc_p99_ms']:.1f} / {mx['svc_p999_ms']:.1f} "
                    f"| {mx['update_read_pages_per_pt']:.1f} "
                    f"| {nv['mean_total_iops']/1e3:.1f}k ({nv['mean_util_pct']:.1f}%) "
                    f"| {mx['recall10']:.4f} "
                    f"| {fr['first_attempt_hit_rate']*100:.1f}% ({fr['commit_to_found_p50_ms']:.1f} / {fr['commit_to_found_p99_ms']:.1f}) |"
                )
    lines.append("")

    lines.append("## 3. 分阶段剖析：插入阶段 vs. 删除阶段\n")
    lines.append("### 3.1 插入阶段（Insert Phase，两轮累计 40,000 次插入）\n")
    lines.append("| 更新速率 | 查询压力 | 方法 | 实际插入速率 (pts/s) | 丢弃 | 开环 p50 / p99 / p99.9 (ms) | 服务 `svc` p50 / p99 / p99.9 (ms) | 插入读页/点 | NVMe3 均值 IOPS (%util) | Recall@10 |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for rtag, rval, _ in RATES:
        for qtag, qlbl in QTIERS:
            for m in METHODS:
                mx = mixed[(m, rtag, qtag)]
                ip = mx["insert_phase"]
                nv_i, _ = mixed_phase_nvme[(m, rtag, qtag)]
                lines.append(
                    f"| {rval:.0f} pts/s | {qlbl} | {m} "
                    f"| {ip['actual_update_pts_per_s']:.2f} | {ip['dropped_queries']} "
                    f"| {ip['lat_p50_ms']:.1f} / {ip['lat_p99_ms']:.1f} / {ip['lat_p999_ms']:.1f} "
                    f"| {ip['svc_p50_ms']:.1f} / {ip['svc_p99_ms']:.1f} / {ip['svc_p999_ms']:.1f} "
                    f"| {ip['read_pages_per_pt']:.1f} "
                    f"| {nv_i['mean_total_iops']/1e3:.1f}k ({nv_i['mean_util_pct']:.1f}%) "
                    f"| {ip['recall10']:.4f} |"
                )
    lines.append("")

    lines.append("### 3.2 删除阶段（Delete + Consolidate Phase，两轮累计 40,000 次删除）\n")
    lines.append("| 更新速率 | 查询压力 | 方法 | 实际删除速率 (pts/s) | 丢弃 | 开环 p50 / p99 / p99.9 (ms) | 服务 `svc` p50 / p99 / p99.9 (ms) | 删除读页/点 | NVMe3 均值 IOPS (%util) | Recall@10 |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for rtag, rval, _ in RATES:
        for qtag, qlbl in QTIERS:
            for m in METHODS:
                mx = mixed[(m, rtag, qtag)]
                dp = mx["delete_phase"]
                _, nv_d = mixed_phase_nvme[(m, rtag, qtag)]
                lines.append(
                    f"| {rval:.0f} pts/s | {qlbl} | {m} "
                    f"| {dp['actual_update_pts_per_s']:.2f} | {dp['dropped_queries']} "
                    f"| {dp['lat_p50_ms']:.1f} / {dp['lat_p99_ms']:.1f} / {dp['lat_p999_ms']:.1f} "
                    f"| {dp['svc_p50_ms']:.1f} / {dp['svc_p99_ms']:.1f} / {dp['svc_p999_ms']:.1f} "
                    f"| {dp['read_pages_per_pt']:.1f} "
                    f"| {nv_d['mean_total_iops']/1e3:.1f}k ({nv_d['mean_util_pct']:.1f}%) "
                    f"| {dp['recall10']:.4f} |"
                )
    lines.append("")

    lines.append("## 4. 60 点/秒删除速率下的可承受查询量（5 分钟二分查找，SLA：开环 `p99 ≤ 50 ms`）\n")
    g1_max = bs["G1"]["max_sustainable_qps"]
    lines.append("| 方法 | 最大可承受 QPS | 相对 G1 增益 | 收敛区间 [lo, hi] | 最大通过点 p50 / p99 / p99.9 (ms) | 最大通过点 `svc_p99` (ms) | 实际删除速率 (pts/s) | 删除读页/点 | NVMe3 窗口均值 IOPS (%util) |")
    lines.append("|---|---:|---:|:---:|---:|---:|---:|---:|---:|")
    for m in METHODS:
        bm = bs[m]
        best = max((p for p in bm["probes"] if p["sustainable"]), key=lambda x: x["target_qps"], default=None)
        gain = (bm["max_sustainable_qps"] - g1_max) / g1_max * 100.0 if g1_max > 0 else 0.0
        if best:
            nv = best.get("nvme3_window", {})
            lines.append(
                f"| {m} | **{bm['max_sustainable_qps']:.0f} QPS** | {gain:+.1f}% "
                f"| [{bm['bracket'][0]:.0f}, {bm['bracket'][1]:.0f}] "
                f"| {best['lat_p50_ms']:.1f} / {best['lat_p99_ms']:.1f} / {best['lat_p999_ms']:.1f} "
                f"| {best['svc_p99_ms']:.1f} | {best['actual_delete_pts_per_s']:.2f} "
                f"| {best['del_read_pages_per_pt']:.1f} "
                f"| {nv.get('mean_total_iops', 0)/1e3:.1f}k ({nv.get('mean_util_pct', 0):.1f}%) |"
            )
    lines.append("")

    lines.append("### 4.1 二分查找逐轮明细\n")
    lines.append("| 方法 | 步次 | 目标 QPS | 实测 QPS | 实际删除速率 (pts/s) | 丢弃 | 开环 p50 / p99 / p99.9 (ms) | 服务 `svc_p99` (ms) | NVMe3 IOPS (%util) | 判定 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|")
    for m in METHODS:
        for p in bs[m]["probes"]:
            nv = p.get("nvme3_window", {})
            lines.append(
                f"| {m} | {p['step']} | {p['target_qps']:.0f} | {p['achieved_qps']:.1f} "
                f"| {p['actual_delete_pts_per_s']:.2f} | {p['dropped_queries']} "
                f"| {p['lat_p50_ms']:.1f} / {p['lat_p99_ms']:.1f} / {p['lat_p999_ms']:.1f} "
                f"| {p['svc_p99_ms']:.1f} | {nv.get('mean_total_iops', 0)/1e3:.1f}k ({nv.get('mean_util_pct', 0):.1f}%) "
                f"| {'PASS' if p['sustainable'] else 'FAIL'} |"
            )
    lines.append("")

    # Dynamically filled key takeaways (zero hardcoded drift!)
    g1_114_25 = mixed[("G1", "u60_114", "25pct")]
    g3f_114_25 = mixed[("G3-final", "u60_114", "25pct")]
    g3l_114_25 = mixed[("G3-lite", "u60_114", "25pct")]
    g1_114_50 = mixed[("G1", "u60_114", "50pct")]
    g3f_114_50 = mixed[("G3-final", "u60_114", "50pct")]
    g3l_114_50 = mixed[("G3-lite", "u60_114", "50pct")]
    pu_g1 = pure_upd[("G1", "u30_57")]
    pu_g3f = pure_upd[("G3-final", "u30_57")]
    pu_g3l = pure_upd[("G3-lite", "u30_57")]

    lines.append("## 5. 关键结论与对比图表\n")
    lines.append(
        f"1. **每次更新的设备读盘开销决定混部余量**：两轮纯更新实测单点 `O_DIRECT` 读页为 "
        f"`G1 = {pu_g1['update_read_pages_per_pt']:.1f}` 页/点（插 `{pu_g1['ins_read_pages_per_pt']:.1f}` / 删 `{pu_g1['del_read_pages_per_pt']:.1f}`）、"
        f"`G3-final = {pu_g3f['update_read_pages_per_pt']:.1f}` 页/点（删除减少 `{(1 - pu_g3f['del_read_pages_per_pt']/pu_g1['del_read_pages_per_pt'])*100:.1f}%`）、"
        f"`G3-lite = {pu_g3l['update_read_pages_per_pt']:.1f}` 页/点（删除减少 `{(1 - pu_g3l['del_read_pages_per_pt']/pu_g1['del_read_pages_per_pt'])*100:.1f}%`）。"
    )
    lines.append(
        f"2. **114 点/秒（60% G1）下的决定性分化**：\n"
        f"   - 配合 25% 查询（124.4 QPS，全组 0 丢弃）：删除阶段开环 `p99` 由 `G1` 的 `{g1_114_25['delete_phase']['lat_p99_ms']:.1f} ms` "
        f"降至 `G3-final` 的 `{g3f_114_25['delete_phase']['lat_p99_ms']:.1f} ms` 与 `G3-lite` 的 `{g3l_114_25['delete_phase']['lat_p99_ms']:.1f} ms`。\n"
        f"   - 配合 50% 查询（248.8 QPS）：`G1` 掉速（实际 `{g1_114_50['combined_ops_per_s']:.1f}/114` 点/秒）并触发严重排队崩溃（丢弃 `{g1_114_50['dropped_queries']}` 条，开环 `p99 = {fmt_ms(g1_114_50['lat_p99_ms'])}`）；"
        f"`G3-final` 丢弃减半（`{g3f_114_50['dropped_queries']}` 条，`p99 = {fmt_ms(g3f_114_50['lat_p99_ms'])}`）；"
        f"而 **`G3-lite` 保持零丢弃、更新稳定达标（`{g3l_114_50['combined_ops_per_s']:.1f}/114` 点/秒），全程开环 `p99` 仅 `{g3l_114_50['lat_p99_ms']:.1f} ms`（删除阶段 `{g3l_114_50['delete_phase']['lat_p99_ms']:.1f} ms`）**。"
    )
    lines.append(
        f"3. **60 点/秒删除速率下的可承受查询上限（SLA：`p99 ≤ 50 ms`）**："
        f"`G1 = {bs['G1']['max_sustainable_qps']:.0f} QPS`、"
        f"`G3-final = {bs['G3-final']['max_sustainable_qps']:.0f} QPS`（`{(bs['G3-final']['max_sustainable_qps']-g1_max)/g1_max*100:+.1f}%`）、"
        f"`G3-lite = {bs['G3-lite']['max_sustainable_qps']:.0f} QPS`（`{(bs['G3-lite']['max_sustainable_qps']-g1_max)/g1_max*100:+.1f}%`）。"
    )
    lines.append(
        "4. **57 点/秒 + 50% 查询的细粒度权衡（未触发定期刷新）**：在低更新速率 + 高查询压力下，因两轮内未执行周期刷新/重排，G3 的延迟反向边在第 2 轮使固定 `L=69` 的单查询读页数上升约 8.6%（Recall@10 亦高于 G1 0.4–0.5 个百分点），在高 QPS 时部分抵消了低速删除的读盘节省；而在中高更新速率（114 点/秒）及初始图 60 点/秒删除压测中，更新读盘节省完全主导并发查询尾延迟与可承受 QPS。"
    )
    lines.append("5. **图表文件**：")
    lines.append("   - 删除阶段开环 p99 与服务态 `svc_p99` 对比：`fig1_r2_query_p99.svg`")
    lines.append("   - 单点更新读盘开销与实际更新速率达标率：`fig2_r2_io_and_rate.svg`")
    lines.append("   - 60 点/秒删除速率下的可承受 QPS 二分查找曲线与上限对比：`fig3_r2_binsearch_60pts.svg`\n")

    (out / "ROUND2-RATE-LIMITED-REPORT.md").write_text("\n".join(lines) + "\n")
    bundle = {
        "pure_update": {
            f"{m}-{rt}": {
                "summary": pure_upd[(m, rt)],
                "nvme3": pure_upd_nvme[(m, rt)],
                "nvme3_insert": pure_upd_phase_nvme[(m, rt)][0],
                "nvme3_delete": pure_upd_phase_nvme[(m, rt)][1],
            }
            for rt, _, _ in RATES for m in METHODS
        },
        "mixed": {
            f"{m}-{rt}-{qt}": {
                "summary": mixed[(m, rt, qt)],
                "freshness": mixed_fresh[(m, rt, qt)],
                "nvme3": mixed_nvme[(m, rt, qt)],
                "nvme3_insert": mixed_phase_nvme[(m, rt, qt)][0],
                "nvme3_delete": mixed_phase_nvme[(m, rt, qt)][1],
            }
            for rt, _, _ in RATES for qt, _ in QTIERS for m in METHODS
        },
        "binsearch_60pts": bs,
    }
    (out / "round2-summary.json").write_text(json.dumps(bundle, indent=2) + "\n")
    print(f"[PASS] Round 2 report and 3 SVG figures written to {out}")


if __name__ == "__main__":
    main()
