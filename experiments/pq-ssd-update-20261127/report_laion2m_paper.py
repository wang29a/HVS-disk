"""Render the Laion 2M experiment tables and figures from raw batch records."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median
import subprocess
import sys

from run_laion2m_paper import ABLATIONS, MAIN


FILES = ("topology", "coordinates", "pq")
NANO = 1e9


def read(root, name):
    return json.loads((root / (name + ".json")).read_text())


def aggregate(rows, limit=None):
    selected = rows["updates"][:limit]
    return sum(r["points"] for r in selected) / sum(r["inclusive_seconds"] for r in selected)


def batch_rows(names, data):
    for case, op, group, ablation, count in names:
        d = data[case]
        if not all(len(d[n]) == count for n in ("updates", "audits", "queries")):
            raise ValueError("batch counts differ in " + case)
        repack = {r["batch"]:r for r in d["repacks"]}
        for row, audit, query in zip(d["updates"], d["audits"], d["queries"]):
            batch = row["batch"]
            if batch != audit["batch"] or batch != query["batch"]:
                raise ValueError("batch result and query do not match")
            p = repack.get(batch, {})
            phases = row["phase_ns"]
            repairs = row.get("repair_tiers", [])
            yield dict(case=case, op=op, group=group, ablation=ablation, batch=batch,
                       points=row["points"], updates_s=row["seconds"], repack_s=p.get("seconds", 0),
                       inclusive_s=row["inclusive_seconds"], update_throughput=row["points_per_s"],
                       throughput=row["points"]/row["inclusive_seconds"], update_CPU_s=row["update_cpu_us"]/1e6,
                       insert_search_thread_s=phases[1]/NANO if op=="insert" else "",
                       insert_prune_thread_s=phases[2]/NANO if op=="insert" else "",
                       insert_reverse_thread_s=phases[4]/NANO if op=="insert" else "",
                       insert_reverse_reprune_thread_s=row["reprune_ns"]/NANO if op=="insert" else "",
                       insert_write_s=row["insert_flush_ns"]/NANO if op=="insert" else "",
                       insert_refresh_s=row["backlink_refresh_ns"]/NANO if op=="insert" else "",
                       refreshed_nodes=row["backlink_refresh_rows"],
                       insert_center_s=row["insert_center_ns"]/NANO if op=="insert" else "",
                       delete_plan_s=row["consolidate_plan_ns"]/NANO if op=="delete" else "",
                       delete_repair_s=row["consolidate_repair_wall_ns"]/NANO if op=="delete" else "",
                       delete_prune_thread_s=row["consolidate_prune_ns"]/NANO if op=="delete" else "",
                       delete_write_s=row["consolidate_write_ns"]/NANO if op=="delete" else "",
                       delete_entry_s=row["consolidate_entry_ns"]/NANO if op=="delete" else "",
                       delete_repair_nodes=row["repair_nodes"] if op=="delete" else "",
                       delete_light_nodes=row["repair_rows"][0] if op=="delete" else "",
                       delete_medium_nodes=row["repair_rows"][1] if op=="delete" else "",
                       delete_heavy_nodes=row["repair_rows"][2] if op=="delete" else "",
                       delete_light_thread_s=row["repair_ns"][0]/NANO if op=="delete" else "",
                       delete_medium_thread_s=row["repair_ns"][1]/NANO if op=="delete" else "",
                       delete_heavy_thread_s=row["repair_ns"][2]/NANO if op=="delete" else "",
                       device_read_iops=row["device_reads"]/row["seconds"],
                       device_read_iops_inclusive=(row["device_reads"]+p.get("device_reads",0))/row["inclusive_seconds"],
                       device_writes=row["device_writes"], repack_device_writes=p.get("device_writes",0),
                       new_zero_indegree=audit["new_zero_indegree"], unreachable_live=audit["unreachable_live"],
                       stale_edges=audit.get("stale_edges",""), edge_count=audit.get("total_edges",""),
                       recall=query["recall"], query_mean_ms=query["mean_us"]/1000,
                       query_pq_pages=query["pq_read_pages"]/query["queries"],
                       peak_RSS_MiB=row["peak_rss_kib_process"]/1024, incoming_MiB=row["incoming_bytes"]/2**20,
                       **{f+"_read_pages":row[f+"_read_pages"] for f in FILES},
                       **{f+"_write_pages":row[f+"_write_pages"] for f in FILES},
                       **{f+"_repack_read_pages":p.get(f+"_read_pages",0) for f in FILES},
                       **{f+"_repack_write_pages":p.get(f+"_write_pages",0) for f in FILES},
                       **{f"_repair_tier{i}_thread_s":sum(v["wall_ns"] for v in tier["steps"])/NANO
                          for i,tier in enumerate(repairs)})


def csv_file(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def static_rows(data, family):
    for case, series in data.items():
        if len(series)!=3 or any(len(r)!=5 for r in series):
            raise ValueError("paired query coverage incomplete for " + case)
        for alpha in sorted(series[0], key=float):
            good = [r[alpha] for r in series if "mean_us" in r[alpha]]
            if len(good) == 3:
                latency = median(x["mean_us"] for x in good)/1000
                pages = median(x["pq_pages"] for x in good)
                span = [min(x["mean_us"] for x in good)/1000,max(x["mean_us"] for x in good)/1000]
            else:
                latency = pages = ""
                span = ["",""]
            yield dict(family=family,case=case,alpha=alpha,paired_rounds=len(good),mean_ms=latency,
                       min_ms=span[0],max_ms=span[1],pq_pages=pages)


def ablation_rows(data):
    for case, op, _, _, count in ABLATIONS:
        x, base = data[case], data["G3-"+op]
        d, b = aggregate(x,count), aggregate(base,count)
        qm, qb = x["queries"][count-1], base["queries"][count-1]
        a, v = x["audits"][count-1], base["audits"][count-1]
        yield dict(case=case,op=op,batches=count,baseline_throughput=b,throughput=d,delta_throughput=d/b-1,
                   recall_delta_pp=100*(qm["recall"]-qb["recall"]),
                   latency_delta=(qm["mean_us"]/qb["mean_us"]-1),
                   unreachable_delta=a["unreachable_live"]-v["unreachable_live"],
                   zero_indegree_events_delta=sum(a["new_zero_indegree"] for a in x["audits"][:count])-
                                              sum(a["new_zero_indegree"] for a in base["audits"][:count]))


def generate(root):
    data = {recipe[0]:read(root,recipe[0]+"-results") for recipe in MAIN+ABLATIONS}
    rows = list(batch_rows(MAIN+ABLATIONS,data))
    csv_file(root/"batches.csv",rows)
    query = [r for name in ("insert-main","delete-main","insert-ablation")
             for r in static_rows(read(root,name+"-query-results"),name)]
    csv_file(root/"final-query.csv",query)
    ablated = list(ablation_rows(data))
    csv_file(root/"ablation.csv",ablated)
    plotter = Path(__file__).with_name("plot_laion2m_paper.R")
    subprocess.run(["Rscript",str(plotter),str(root)],check=True)
    report = [
        "# Laion 200 万 · 正式更新主对比和消融", "",
        "G1 为 DEG 增量插入与 FreshDiskANN 式删除重连。G2 为 ACTIVE 直接移植。"
        "G3 为 ACTIVE 加磁盘设计。全部更新用双精度累加的 AVX-512 精确距离，"
        "8 个 NUMA3 物理核、4 KiB BFS PQ、零全局 PQ 缓存、L_ins=100、增量中心。"
        "更新和查询使用 NVMe3 O_DIRECT。每组更新一轮。", "",
        "吞吐用总点数除以批次更新时间与 PQ 重排时间之和。"
        "审计、固定查询、上盘、进程加载和归档在更新计时区间外。"
        "每批峰值 RSS 覆盖该回放进程从加载到更新完成，ACTIVE 入邻居表另计。", "",
        "## 主对比", "",
        "| 方法 | 插入点/秒 | 删除点/秒 |",
        "|---|---:|---:|",
    ]
    for g in ("G1","G2","G3"):
        values = [aggregate(data[g+"-"+op]) for op in ("insert","delete")]
        report.append(f"| {g} | {values[0]:.2f} | {values[1]:.2f} |")
    for g in ("G1","G2"):
        factors = [aggregate(data["G3-"+op])/aggregate(data[g+"-"+op]) for op in ("insert","delete")]
        report.append(f"| G3 / {g} | {factors[0]:.2f}× | {factors[1]:.2f}× |")
    report.extend([
        "", "## 结构、召回与内存", "",
        "新增零入度为逐批事件累计，不可达存活点从每批入口集合仅沿存活节点遍历。"
        "固定 L 查询使用 α=0.5、L=100 及该批次存活点集的真值。", "",
        "| 方法和负载 | 累计新增零入度事件 | 第 10 批不可达存活点 | 第 10 批 Recall@10 |"
        " 第 10 批均延迟（ms） | 峰值 RSS（MiB） | 最大入邻居表（MiB） |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for case, _, _, _, _ in MAIN:
        d=data[case]
        a,q=d["audits"][-1],d["queries"][-1]
        report.append(f"| {case} | {sum(r['new_zero_indegree'] for r in d['audits']):,} | "
                      f"{a['unreachable_live']:,} | {q['recall']:.2%} | {q['mean_us']/1000:.3f} | "
                      f"{max(r['peak_rss_kib_process'] for r in d['updates'])/1024:.1f} | "
                      f"{max(r['incoming_bytes'] for r in d['updates'])/2**20:.1f} |")
    report.extend([
        "", "## 末图配对查询", "",
        "同批复制，静置 10 分钟，权重倒序，三轮轮换索引测量顺序。仅用调参集选择 L，"
        "各轮在报告集的 95% ID Recall@10 处内插。延迟和 PQ 页为三轮中位数。", "",
        "| 对照 | 索引 | α | 平均延迟（ms） | 范围（ms） | PQ 页/查询 | 可内插轮数 |",
        "|---|---|---:|---:|---|---:|---:|",
    ])
    for r in query:
        vals=[f"{r['mean_ms']:.3f}",f"{r['min_ms']:.3f}–{r['max_ms']:.3f}",f"{r['pq_pages']:.2f}"] if r["paired_rounds"]==3 else ["—"]*3
        report.append(f"| {r['family']} | {r['case']} | {r['alpha']} | " + " | ".join(vals) + f" | {r['paired_rounds']}/3 |")
    report.extend([
        "", "## G3 消融", "",
        "对照取 G3 相同批数的前缀。取消延迟追加时也无需刷新过时边，仍保留定期 PQ 重排。"
        "取消定期 PQ 重排时保留第 5、10 批的刷新。", "",
        "| 去掉的组件 | 批数 | G3 → 消融（点/秒） | 吞吐变化 | 最后一批召回（百分点） |"
        " 最后一批延迟变化 | 不可达点变化 | 新增零入度事件变化 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in ablated:
        report.append(f"| {r['case']} | {r['batches']} | {r['baseline_throughput']:.2f} → {r['throughput']:.2f} | "
                      f"{r['delta_throughput']:+.1%} | {r['recall_delta_pp']:+.3f} | {r['latency_delta']:+.1%} | "
                      f"{r['unreachable_delta']:+,} | {r['zero_indegree_events_delta']:+,} |")
    report.extend(["", "逐批阶段耗时、文件读写页、设备 IOPS 和结构在 batches.csv。逐批吞吐与召回曲线在 update-curves.pdf。"
                   "末图配对和消融的可复算数据分别在 final-query.csv 和 ablation.csv。"
                   "归档身份、查询括点和原始回放日志位于同一实验目录。"])
    (root/"LAION2M-PAPER-REPORT.md").write_text("\n".join(report)+"\n",encoding="utf-8")


if __name__=="__main__":
    generate(Path(sys.argv[1]))
